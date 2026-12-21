// LumaCompose — tap an object in the camera's viewfinder: compose for that object, not for
// the whole scene. Compiled with ARC (the rest of LumaFix is MRC).
//
//   pick      the tap still focuses (the app's own gesture is untouched); here the object
//             under the finger is found in the latest viewfinder frame: a person or animal
//             box containing the point, else the foreground instance (Vision's subject
//             masks) at the point, else a small box around it
//   compose   candidate framings around that object (luma_compose_candidates: 3 sizes x
//             left third / centre / right third) are cropped from the frame and scored by
//             LumaVision's framing head (the view score of the CPC / GAIC-trained head);
//             the best one wins (tight crops pay for lost detail)
//   apply     the zoom ramps to the chosen size; a guide box shows where the object should
//             sit and an arrow says which way to turn the phone (the phone cannot pan itself)
//             until the object is there; then "构图完成". Vision's tracker follows the
//             object on the viewfinder frames meanwhile
//   cancel    tap the same object again, or it ends by itself 2.5 s after "done" / 2 s
//             after the object is lost
//
// Zooming from here is a manual zoom as far as the app is concerned: its AI framing steps
// aside (as after a pinch), which is what a tap on an object asks for.

#import <AVFoundation/AVFoundation.h>
#import <CoreImage/CoreImage.h>
#import <UIKit/UIKit.h>
#import <Vision/Vision.h>

#import "LumaCompose.h"
#import "LumaFixCommon.h"
#import "LumaLens.h"
#import "LumaModels.h"
#include "LumaPolicy.h"

#if !__has_feature(objc_arc)
#error "LumaCompose.m must be compiled with -fobjc-arc"
#endif

static dispatch_queue_t gQueue;  // all state below is touched on this queue only
static VNSequenceRequestHandler *gSequence;
static VNDetectedObjectObservation *gObject;
static luma_box gNow;            // the object now, upright frame fractions
static luma_compose_crop gGoal;  // the chosen framing; u, v = where the object should sit
static BOOL gActive;
static double gPauseUntil, gDoneAt, gLostSince, gZoomRatio = 1;
static CGImageRef gTracked;      // the frame last tracked (retained)

static double LCNow(void) { return CACurrentMediaTime(); }

/// Back-camera viewfinder frames come either upright or as the landscape sensor image.
static CGImagePropertyOrientation LCOrientation(CGImageRef img) {
    return CGImageGetWidth(img) > CGImageGetHeight(img) ? kCGImagePropertyOrientationRight
                                                       : kCGImagePropertyOrientationUp;
}

/// Vision box (normalised, bottom-left origin, in the oriented image) -> top-left luma_box.
static luma_box LCBox(CGRect b) {
    return (luma_box){CGRectGetMidX(b), 1 - CGRectGetMidY(b), b.size.width, b.size.height};
}

static CGRect LCVisionRect(luma_box b) {
    return CGRectMake(b.x - b.w / 2, 1 - b.y - b.h / 2, b.w, b.h);
}

/// The upright frame, for cropping candidates.
static CGImageRef LCUpright(CGImageRef img) {  // +1
    if (LCOrientation(img) == kCGImagePropertyOrientationUp) return CGImageRetain(img);
    static CIContext *ctx;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ ctx = [CIContext contextWithOptions:nil]; });
    CIImage *ci = [[CIImage imageWithCGImage:img] imageByApplyingCGOrientation:kCGImagePropertyOrientationRight];
    return [ctx createCGImage:ci fromRect:ci.extent];
}

#pragma mark - Picking the object under the finger

/// The bounding box of the foreground instance at the point, from Vision's subject masks.
static BOOL LCInstanceAt(VNInstanceMaskObservation *o, double u, double v, luma_box *out) {
    CVPixelBufferRef m = o.instanceMask;
    if (!m) return NO;
    CVPixelBufferLockBaseAddress(m, kCVPixelBufferLock_ReadOnly);
    size_t W = CVPixelBufferGetWidth(m), H = CVPixelBufferGetHeight(m), row = CVPixelBufferGetBytesPerRow(m);
    const uint8_t *p = CVPixelBufferGetBaseAddress(m);
    size_t px = (size_t)fmin(W - 1, fmax(0, u * W)), py = (size_t)fmin(H - 1, fmax(0, v * H));
    uint8_t label = p[py * row + px];
    BOOL ok = NO;
    if (label) {
        size_t x0 = W, y0 = H, x1 = 0, y1 = 0;
        for (size_t y = 0; y < H; y++)
            for (size_t x = 0; x < W; x++)
                if (p[y * row + x] == label) {
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
        if (x1 >= x0 && y1 >= y0) {
            *out = (luma_box){(x0 + x1 + 1) / 2.0 / W, (y0 + y1 + 1) / 2.0 / H, (x1 - x0 + 1.0) / W, (y1 - y0 + 1.0) / H};
            ok = YES;
        }
    }
    CVPixelBufferUnlockBaseAddress(m, kCVPixelBufferLock_ReadOnly);
    return ok;
}

static luma_box LCPick(CGImageRef frame, double u, double v, const char **how) {
    VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithCGImage:frame orientation:LCOrientation(frame)
                                                                      options:@{}];
    VNDetectHumanRectanglesRequest *humans = [[VNDetectHumanRectanglesRequest alloc] init];
    humans.upperBodyOnly = NO;
    VNRecognizeAnimalsRequest *animals = [[VNRecognizeAnimalsRequest alloc] init];
    NSMutableArray *reqs = [NSMutableArray arrayWithObjects:humans, animals, nil];
    VNGenerateForegroundInstanceMaskRequest *mask = nil;
    if (@available(iOS 17.0, *)) {
        mask = [[VNGenerateForegroundInstanceMaskRequest alloc] init];
        [reqs addObject:mask];
    }
    [h performRequests:reqs error:nil];
    // the smallest person / animal box containing the point
    luma_box best = {0};
    double bestArea = 2;
    NSMutableArray *boxes = [NSMutableArray arrayWithArray:humans.results ?: @[]];
    [boxes addObjectsFromArray:animals.results ?: @[]];
    for (VNDetectedObjectObservation *o in boxes) {
        luma_box b = LCBox(o.boundingBox);
        if (fabs(u - b.x) <= b.w / 2 && fabs(v - b.y) <= b.h / 2 && b.w * b.h < bestArea) {
            best = b;
            bestArea = b.w * b.h;
        }
    }
    if (bestArea < 2) {
        *how = "person/animal";
        return best;
    }
    if (@available(iOS 17.0, *)) {
        VNInstanceMaskObservation *m = mask.results.firstObject;
        if (m && LCInstanceAt(m, u, v, &best) && best.w * best.h < 0.85) {
            *how = "subject mask";
            return best;
        }
    }
    *how = "point";
    return (luma_box){u, v, 0.18, 0.18 * 3.0 / 4.0};
}

#pragma mark - Choosing the framing

/// Scores the candidate framings around `object` with the framing head; returns the count scored.
static int LCChoose(CGImageRef frame, luma_box object, luma_compose_crop *best, double *bestScore) {
    luma_compose_crop c[LUMA_COMPOSE_MAX];
    int n = luma_compose_candidates(&object, c), scored = 0;
    CGImageRef up = LCUpright(frame);
    double W = CGImageGetWidth(up), H = CGImageGetHeight(up);
    *bestScore = -INFINITY;
    for (int i = 0; i < n; i++) {
        double h = c[i].f / 2;
        CGRect r = CGRectMake((c[i].cx - h) * W, (c[i].cy - h) * H, c[i].f * W, c[i].f * H);
        CGImageRef crop = CGImageCreateWithImageInRect(up, CGRectIntegral(r));
        if (!crop) continue;
        LumaVisionOut out;
        BOOL ok = LMRunVisionOnImage(crop, &out);
        CGImageRelease(crop);
        if (!ok) continue;
        double view = isfinite(out.framing[0]) ? out.framing[0] : out.composition[0];
        double s = luma_compose_score(view, &c[i]);
        scored++;
        if (s > *bestScore) {
            *bestScore = s;
            *best = c[i];
        }
    }
    CGImageRelease(up);
    if (!scored && n) {  // no model: the rule of thirds at the middle size
        *best = c[n > 3 ? 3 : 0];
        *bestScore = 0;
    }
    return scored;
}

#pragma mark - Overlay (passes every touch through)

@interface LCOverlayWindow : UIWindow
@end
@implementation LCOverlayWindow
- (UIView *)hitTest:(CGPoint)point withEvent:(UIEvent *)event { return nil; }
@end

static LCOverlayWindow *gOverlay;
static CAShapeLayer *gGoalLayer, *gObjectLayer;
static UILabel *gGuide;

/// Where the app draws the viewfinder (measured on the iPhone 11 simulator: full width, 3:4,
/// 63 pt below the safe area's top).
static CGRect LCPreviewRect(UIWindowScene *scene) {
    CGRect s = scene.coordinateSpace.bounds;
    UIEdgeInsets safe = UIEdgeInsetsZero;
    for (UIWindow *w in scene.windows)
        if (w.rootViewController && ![w isKindOfClass:[LCOverlayWindow class]]) safe = w.safeAreaInsets;
    return CGRectMake(0, safe.top + 63, s.size.width, s.size.width * 4 / 3);
}

static void LCEnsureOverlay(UIWindowScene *scene) {
    if (gOverlay || !scene) return;
    gOverlay = [[LCOverlayWindow alloc] initWithWindowScene:scene];
    gOverlay.windowLevel = UIWindowLevelNormal + 0.5;
    gOverlay.backgroundColor = UIColor.clearColor;
    gOverlay.userInteractionEnabled = NO;
    UIViewController *vc = [[UIViewController alloc] init];
    vc.view.backgroundColor = UIColor.clearColor;
    vc.view.userInteractionEnabled = NO;
    gOverlay.rootViewController = vc;
    gGoalLayer = [CAShapeLayer layer];
    gGoalLayer.strokeColor = [UIColor colorWithWhite:1 alpha:0.9].CGColor;
    gGoalLayer.fillColor = UIColor.clearColor.CGColor;
    gGoalLayer.lineWidth = 2;
    gGoalLayer.lineDashPattern = @[ @8, @6 ];
    gObjectLayer = [CAShapeLayer layer];
    gObjectLayer.strokeColor = [UIColor colorWithRed:1 green:0.8 blue:0.04 alpha:1].CGColor;
    gObjectLayer.fillColor = UIColor.clearColor.CGColor;
    gObjectLayer.lineWidth = 2;
    [vc.view.layer addSublayer:gGoalLayer];
    [vc.view.layer addSublayer:gObjectLayer];
    gGuide = [[UILabel alloc] init];
    gGuide.font = [UIFont systemFontOfSize:17 weight:UIFontWeightSemibold];
    gGuide.textColor = UIColor.whiteColor;
    gGuide.textAlignment = NSTextAlignmentCenter;
    gGuide.backgroundColor = [UIColor colorWithWhite:0 alpha:0.5];
    gGuide.layer.cornerRadius = 14;
    gGuide.clipsToBounds = YES;
    [vc.view addSubview:gGuide];
    gOverlay.hidden = YES;
}

static void LCShow(BOOL active, luma_box now, luma_compose_crop goal, double ratio, int turnX, int turnY, BOOL done,
                   BOOL lost) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!gOverlay) return;
        BOOL covered = NO;  // another screen of the app (or 跟拍) is up: no guide
        for (UIWindow *w in gOverlay.windowScene.windows) {
            UIViewController *p = w == gOverlay ? nil : w.rootViewController.presentedViewController;
            if (p && p.modalPresentationStyle != UIModalPresentationPopover) covered = YES;
        }
        if (!active || covered) {
            gOverlay.hidden = YES;
            return;
        }
        CGRect p = LCPreviewRect(gOverlay.windowScene);
        gOverlay.frame = gOverlay.windowScene.coordinateSpace.bounds;
        gOverlay.hidden = NO;
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        // the goal: the object at (u, v) of the frame, at its zoomed size
        double gw = fmin(1, now.w * ratio), gh = fmin(1, now.h * ratio);
        CGRect g = CGRectMake(p.origin.x + (goal.u - gw / 2) * p.size.width, p.origin.y + (goal.v - gh / 2) * p.size.height,
                              gw * p.size.width, gh * p.size.height);
        gGoalLayer.path = [UIBezierPath bezierPathWithRoundedRect:g cornerRadius:8].CGPath;
        gGoalLayer.strokeColor = (done ? [UIColor colorWithRed:0.3 green:0.9 blue:0.45 alpha:1]
                                       : [UIColor colorWithWhite:1 alpha:0.9]).CGColor;
        CGRect o = CGRectMake(p.origin.x + (now.x - now.w / 2) * p.size.width, p.origin.y + (now.y - now.h / 2) * p.size.height,
                              now.w * p.size.width, now.h * p.size.height);
        gObjectLayer.path = lost ? nil : [UIBezierPath bezierPathWithRoundedRect:o cornerRadius:8].CGPath;
        [CATransaction commit];
        NSString *t;
        if (lost) t = @"找不到这个物体了";
        else if (done) t = @"构图完成 ✓";
        else {
            NSMutableArray *parts = [NSMutableArray array];
            if (turnX < 0) [parts addObject:@"← 向左转"];
            if (turnX > 0) [parts addObject:@"向右转 →"];
            if (turnY < 0) [parts addObject:@"↑ 抬高"];
            if (turnY > 0) [parts addObject:@"↓ 放低"];
            t = parts.count ? [parts componentsJoinedByString:@"  "] : @"保持";
        }
        gGuide.text = [@"  " stringByAppendingString:[t stringByAppendingString:@"  "]];
        [gGuide sizeToFit];
        CGRect lf = gGuide.frame;
        lf.size.height = 30;
        lf.origin = CGPointMake(CGRectGetMidX(p) - lf.size.width / 2, p.origin.y + 12);
        gGuide.frame = lf;
    });
}

#pragma mark - Running

static void LCZoom(double ratio) {
    AVCaptureDevice *d = LLCopyDevice();
    if (!d || d.position == AVCaptureDevicePositionFront || fabs(ratio - 1) < 0.05) return;
    double target = d.videoZoomFactor * ratio;
    target = fmax(d.minAvailableVideoZoomFactor, fmin(fmin(d.maxAvailableVideoZoomFactor, 15.0), target));
    NSError *e = nil;
    if ([d lockForConfiguration:&e]) {
        [d rampToVideoZoomFactor:target withRate:2.0];
        [d unlockForConfiguration];
    }
    gZoomRatio = target / fmax(d.videoZoomFactor, 1e-3);
    // tracking pauses while the zoom moves: the box grows faster than the tracker likes
    gPauseUntil = LCNow() + fabs(log2(fmax(gZoomRatio, 1e-3))) / 2.0 + 0.35;
}

static void LCStep(void) {
    if (!gActive) return;
    double now = LCNow();
    CGImageRef f = LMCopyLatestFrame();
    if (!f) return;
    if (f == gTracked) {
        CGImageRelease(f);
        return;
    }
    if (gTracked) CGImageRelease(gTracked);
    gTracked = f;
    if (now < gPauseUntil) return;
    if (gZoomRatio != 1) {  // the zoom has finished: re-seed the tracker where the object should now be
        double r = gZoomRatio;
        gNow = (luma_box){0.5 + (gNow.x - 0.5) * r, 0.5 + (gNow.y - 0.5) * r, gNow.w * r, gNow.h * r};
        gObject = [VNDetectedObjectObservation observationWithBoundingBox:LCVisionRect(gNow)];
        gSequence = [[VNSequenceRequestHandler alloc] init];
        gZoomRatio = 1;
    }
    VNTrackObjectRequest *t = [[VNTrackObjectRequest alloc] initWithDetectedObjectObservation:gObject];
    t.trackingLevel = VNRequestTrackingLevelAccurate;
    BOOL lost = YES;
    if ([gSequence performRequests:@[ t ] onCGImage:f orientation:LCOrientation(f) error:nil]) {
        VNDetectedObjectObservation *o = t.results.firstObject;
        if (o && o.confidence > 0.3) {
            gObject = o;
            gNow = LCBox(o.boundingBox);
            lost = NO;
        }
    }
    if (lost) {
        if (gLostSince == 0) gLostSince = now;
        if (now - gLostSince > 2.0) gActive = NO;
    } else {
        gLostSince = 0;
    }
    int tx = 0, ty = 0;
    BOOL done = !lost && luma_compose_guide(&gNow, gGoal.u, gGoal.v, &tx, &ty);
    if (done && gDoneAt == 0) gDoneAt = now;
    if (!done) gDoneAt = 0;
    if (gDoneAt > 0 && now - gDoneAt > 2.5) gActive = NO;
    LCShow(gActive, gNow, gGoal, 1, tx, ty, done, lost);
}

/// A tap at (u, v) of the viewfinder (upright frame fractions).
static void LCTap(double u, double v) {
    dispatch_async(gQueue, ^{
        if (gActive && fabs(u - gNow.x) < gNow.w / 2 && fabs(v - gNow.y) < gNow.h / 2) {  // same object: cancel
            gActive = NO;
            LCShow(NO, gNow, gGoal, 1, 0, 0, NO, NO);
            return;
        }
        CGImageRef f = LMCopyLatestFrame();
        if (!f) return;
        double t0 = LCNow();
        const char *how = "";
        luma_box obj = LCPick(f, u, v, &how);
        luma_compose_crop best = {0.5, 0.5, 1, 0.5, 0.5};
        double score = 0;
        int scored = LCChoose(f, obj, &best, &score);
        CGImageRelease(f);
        gNow = obj;
        gGoal = best;
        gObject = [VNDetectedObjectObservation observationWithBoundingBox:LCVisionRect(obj)];
        gSequence = [[VNSequenceRequestHandler alloc] init];
        gActive = YES;
        gDoneAt = gLostSince = 0;
        gZoomRatio = 1;
        os_log(gLumaLog, "LumaCompose: tap (%.2f, %.2f) -> %{public}s box (%.2f, %.2f, %.2f x %.2f); best of %d framings: "
               "%.2f of the frame, object at (%.2f, %.2f), score %.2f (%.0f ms)", u, v, how, obj.x, obj.y, obj.w, obj.h,
               scored, best.f, best.u, best.v, score, (LCNow() - t0) * 1000);
        LCZoom(1.0 / best.f);
        LCShow(YES, gNow, gGoal, 1.0 / best.f, 0, 0, NO, NO);
    });
}

#pragma mark - Watching taps on the viewfinder (alongside the app's own gestures)

@interface LCTapWatcher : NSObject <UIGestureRecognizerDelegate>
@end
@implementation LCTapWatcher
- (BOOL)gestureRecognizer:(UIGestureRecognizer *)g shouldRecognizeSimultaneouslyWithGestureRecognizer:(UIGestureRecognizer *)o {
    return YES;
}
- (BOOL)gestureRecognizer:(UIGestureRecognizer *)g shouldReceiveTouch:(UITouch *)touch {
    UIWindow *w = g.view.window;
    UIViewController *p = w.rootViewController.presentedViewController;
    if (!w.windowScene || (p && p.modalPresentationStyle != UIModalPresentationPopover)) return NO;  // another screen is up
    return CGRectContainsPoint(LCPreviewRect(w.windowScene), [touch locationInView:nil]);
}
- (void)tapped:(UITapGestureRecognizer *)g {
    if (g.state != UIGestureRecognizerStateEnded) return;
    CGRect p = LCPreviewRect(g.view.window.windowScene);
    CGPoint pt = [g locationInView:nil];
    LCEnsureOverlay(g.view.window.windowScene);
    LCTap((pt.x - p.origin.x) / p.size.width, (pt.y - p.origin.y) / p.size.height);
}
@end

static LCTapWatcher *gWatcher;
static NSHashTable *gWatched;

static void LCWatch(UIWindow *w) {
    if (!w || [w isKindOfClass:[LCOverlayWindow class]] || [gWatched containsObject:w]) return;
    if (!w.rootViewController || w.windowLevel != UIWindowLevelNormal) return;  // the app's own window only
    UITapGestureRecognizer *t = [[UITapGestureRecognizer alloc] initWithTarget:gWatcher action:@selector(tapped:)];
    t.cancelsTouchesInView = NO;
    t.delaysTouchesBegan = NO;
    t.delaysTouchesEnded = NO;
    t.delegate = gWatcher;
    [w addGestureRecognizer:t];
    [gWatched addObject:w];
    LCEnsureOverlay(w.windowScene);
    os_log(gLumaLog, "LumaCompose: watching taps on the viewfinder");
}

#pragma mark - Self test: a synthetic frame with one object

static CGImageRef LCTestFrame(CGRect *truth) {  // +1
    size_t W = 480, H = 640;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef c = CGBitmapContextCreate(NULL, W, H, 8, 0, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(cs);
    CGContextSetRGBFillColor(c, 0.35, 0.55, 0.8, 1);  // sky
    CGContextFillRect(c, CGRectMake(0, H * 0.45, W, H * 0.55));
    CGContextSetRGBFillColor(c, 0.3, 0.45, 0.25, 1);  // ground
    CGContextFillRect(c, CGRectMake(0, 0, W, H * 0.45));
    // the object: an orange "figure" right of centre (CG origin is bottom-left)
    CGRect fig = CGRectMake(W * 0.55, H * 0.25, W * 0.14, H * 0.3);
    CGContextSetRGBFillColor(c, 0.95, 0.5, 0.15, 1);
    CGContextFillEllipseInRect(c, CGRectMake(fig.origin.x + fig.size.width * 0.2, CGRectGetMaxY(fig) - fig.size.width * 0.6,
                                             fig.size.width * 0.6, fig.size.width * 0.6));
    CGContextFillRect(c, CGRectMake(fig.origin.x, fig.origin.y, fig.size.width, fig.size.height * 0.75));
    CGImageRef img = CGBitmapContextCreateImage(c);
    CGContextRelease(c);
    *truth = CGRectMake(fig.origin.x / W, 1 - CGRectGetMaxY(fig) / H, fig.size.width / W, fig.size.height / H);  // top-left
    return img;
}

static void LCSelfTest(void) {
    CGRect truth;
    CGImageRef f = LCTestFrame(&truth);
    double u = CGRectGetMidX(truth), v = CGRectGetMidY(truth);
    double t0 = LCNow();
    const char *how = "";
    luma_box obj = LCPick(f, u, v, &how);
    luma_compose_crop best = {0.5, 0.5, 1, 0.5, 0.5};
    double score = 0;
    int scored = LCChoose(f, obj, &best, &score);
    double ms = (LCNow() - t0) * 1000;
    CGImageRelease(f);
    BOOL inside = fabs(obj.x - u) < 0.1 && fabs(obj.y - v) < 0.15;
    double h = best.f / 2;
    BOOL framed = obj.x - obj.w / 2 >= best.cx - h - 1e-3 && obj.x + obj.w / 2 <= best.cx + h + 1e-3;
    BOOL ok = inside && framed && scored >= 3 && isfinite(score);
    os_log(gLumaLog, "LumaFix compose selftest: %{public}s picked by %{public}s (%.2f, %.2f, %.2f x %.2f) vs truth "
           "(%.2f, %.2f); %d framings scored, best %.2f of the frame with the object at (%.2f, %.2f), score %.2f, %.0f ms",
           ok ? "ok" : "FAILED", how, obj.x, obj.y, obj.w, obj.h, u, v, scored, best.f, best.u, best.v, score, ms);
}

#pragma mark - Install

void LCCancel(void) {
    if (!gQueue) return;
    dispatch_async(gQueue, ^{
        gActive = NO;
        LCShow(NO, gNow, gGoal, 1, 0, 0, NO, NO);
    });
}

void LCInstall(void) {
    gQueue = dispatch_queue_create("com.example.LumaFix.compose", DISPATCH_QUEUE_SERIAL);
    gWatcher = [[LCTapWatcher alloc] init];
    gWatched = [NSHashTable weakObjectsHashTable];
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:UIWindowDidBecomeKeyNotification object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification *n) { LCWatch(n.object); }];
    [nc addObserverForName:UISceneDidActivateNotification object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification *n) {
                    if (![n.object isKindOfClass:[UIWindowScene class]]) return;
                    for (UIWindow *w in ((UIWindowScene *)n.object).windows) LCWatch(w);
                }];
    // the scene stays inactive while the camera permission alert is up: also watch on visibility
    [nc addObserverForName:UIWindowDidBecomeVisibleNotification object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification *n) { LCWatch(n.object); }];
    for (int i = 1; i <= 5; i++)
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(i * 1.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            for (UIScene *sc in UIApplication.sharedApplication.connectedScenes)
                if ([sc isKindOfClass:[UIWindowScene class]])
                    for (UIWindow *w in ((UIWindowScene *)sc).windows) LCWatch(w);
        });
    [nc addObserverForName:@"UIApplicationDidEnterBackgroundNotification" object:nil queue:nil
                usingBlock:^(NSNotification *n) {
                    dispatch_async(gQueue, ^{
                        gActive = NO;
                        LCShow(NO, gNow, gGoal, 1, 0, 0, NO, NO);
                    });
                }];
    // the tracker follows the object on new viewfinder frames (they arrive at the app's analysis rate)
    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, gQueue);
    dispatch_source_set_timer(timer, DISPATCH_TIME_NOW, (uint64_t)(0.1 * NSEC_PER_SEC), (uint64_t)(0.02 * NSEC_PER_SEC));
    dispatch_source_set_event_handler(timer, ^{ @autoreleasepool { LCStep(); } });
    dispatch_resume(timer);
    static dispatch_source_t keep;
    keep = timer;
    if ([NSProcessInfo.processInfo.environment[@"LUMAFIX_SELFTEST"] isEqualToString:@"1"])
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 18 * NSEC_PER_SEC), gQueue, ^{ @autoreleasepool { LCSelfTest(); } });
}
