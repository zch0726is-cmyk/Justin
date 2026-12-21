// LumaFollow — 跟拍 (tracking shot): a separate full-screen mode, opened from its own
// button, that records a video in which a virtual camera follows the subject.
// Compiled with ARC (the rest of LumaFix is MRC).
//
//   subject   picked automatically (the largest person or animal near the centre)
//             or by tapping it; followed frame to frame by Vision's object tracker
//   motion    LumaMotion.mlmodelc (training/hf/train_motion.py) predicts where the
//             subject will be in 0.2 / 0.4 / 0.6 / 1.0 s from its last second of
//             boxes; constant velocity when the model is missing
//   camera    luma_follow_step (LumaPolicy.c): a crop of the 4K frame that keeps
//             the subject a steady size with room ahead in its direction of travel,
//             moving like a damped camera; arrows ask you to turn the phone when
//             the subject is about to leave the frame (the crop cannot follow
//             past the sensor's edge)
//   output    the crop, 1080 x 1920 HEVC with sound, saved to Photos
//
// The phone cannot turn itself: following means reframing inside the sensor's
// field of view plus telling the person holding it where to point.

#import <AVFoundation/AVFoundation.h>
#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <Photos/Photos.h>
#import <UIKit/UIKit.h>
#import <Vision/Vision.h>
#import <os/lock.h>
#import <objc/runtime.h>

#import "LumaFixCommon.h"
#import "LumaFollow.h"
#import "LumaCompose.h"
#include "LumaPolicy.h"

#if !__has_feature(objc_arc)
#error "LumaFollow.m must be compiled with -fobjc-arc"
#endif

static double LFNow(void) { return CACurrentMediaTime(); }
static UIWindow *gEntry;  // the 跟拍 button's window (see LFInstallEntry)
static void LFPlaceEntry(void);
static BOOL gFollowOpen;

#pragma mark - Engine (tracker + motion model + virtual camera), no UI

@interface LFEngine : NSObject
@property(nonatomic, readonly) luma_follow cam;
@property(nonatomic, readonly) BOOL tracking;
@property(nonatomic, readonly) CGRect subject;  // top-left origin, frame fractions
@property(nonatomic, readonly) BOOL usesModel;
@property(nonatomic) double minCrop;
- (void)selectBox:(CGRect)box;  // top-left origin, frame fractions
- (void)clear;
- (void)process:(CVPixelBufferRef)pb time:(double)t;
- (CGRect)cropInPixels:(CGSize)size;  // Core Image coordinates (origin bottom-left)
@end

@implementation LFEngine {
    luma_track _track;
    luma_follow _cam;
    VNSequenceRequestHandler *_sequence;
    VNDetectedObjectObservation *_target;
    MLModel *_motion;
    double _aspect;
    int _misses;
    double _lastDetect;
    unsigned _frame;
}

- (instancetype)init {
    if ((self = [super init])) {
        _minCrop = 0.5;
        luma_follow_reset(&_cam, _minCrop);
        luma_track_reset(&_track);
        _sequence = [[VNSequenceRequestHandler alloc] init];
        NSURL *url = [[NSBundle mainBundle] URLForResource:@"LumaMotion" withExtension:@"mlmodelc"];
        if (url) {
            MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
            cfg.computeUnits = MLComputeUnitsCPUOnly;  // 30 k multiply-adds: the CPU is quickest
            NSError *error = nil;
            _motion = [MLModel modelWithContentsOfURL:url configuration:cfg error:&error];
            if (!_motion) os_log_error(gLumaLog, "LumaFollow: LumaMotion failed to load: %{public}@", error);
        }
    }
    return self;
}

- (luma_follow)cam { return _cam; }
- (BOOL)usesModel { return _motion != nil; }

- (void)clear {
    _target = nil;
    _tracking = NO;
    luma_track_reset(&_track);
}

- (void)selectBox:(CGRect)box {
    box = CGRectIntersection(box, CGRectMake(0, 0, 1, 1));
    if (CGRectIsEmpty(box)) return;
    CGRect vision = CGRectMake(box.origin.x, 1 - box.origin.y - box.size.height, box.size.width, box.size.height);
    _target = [VNDetectedObjectObservation observationWithBoundingBox:vision];
    _sequence = [[VNSequenceRequestHandler alloc] init];
    luma_track_reset(&_track);
    _subject = box;
    _tracking = YES;
    _misses = 0;
}

/// The largest person or animal, preferring the centre (when nothing is selected).
- (void)autoSelect:(CVPixelBufferRef)pb {
    VNDetectHumanRectanglesRequest *humans = [[VNDetectHumanRectanglesRequest alloc] init];
    humans.upperBodyOnly = NO;
    VNRecognizeAnimalsRequest *animals = [[VNRecognizeAnimalsRequest alloc] init];
    VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:pb options:@{}];
    if (![h performRequests:@[ humans, animals ] error:nil]) return;
    VNDetectedObjectObservation *best = nil;
    double bestScore = 0;
    NSMutableArray *all = [NSMutableArray arrayWithArray:humans.results ?: @[]];
    [all addObjectsFromArray:animals.results ?: @[]];
    for (VNDetectedObjectObservation *o in all) {
        CGRect b = o.boundingBox;
        double dx = CGRectGetMidX(b) - 0.5, dy = CGRectGetMidY(b) - 0.5;
        double score = b.size.width * b.size.height * o.confidence / (1 + 4 * (dx * dx + dy * dy));
        if (score > bestScore && b.size.height > 0.08) bestScore = score, best = o;
    }
    if (best) {
        CGRect b = best.boundingBox;
        [self selectBox:CGRectMake(b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height)];
    }
}

- (void)predictFrom:(const luma_box *)latest time:(double)t pred:(luma_box *)pred sigma:(double *)sigma {
    float in[LUMA_MOTION_IN], out[LUMA_MOTION_OUT];
    if (!luma_motion_features(&_track, t, _aspect, in)) {
        for (int j = 0; j < LUMA_MOTION_H; j++) pred[j] = *latest, sigma[j] = latest->h;
        return;
    }
    BOOL done = NO;
    if (_motion) {
        MLMultiArray *a = [[MLMultiArray alloc] initWithShape:@[ @1, @(LUMA_MOTION_IN) ] dataType:MLMultiArrayDataTypeFloat32
                                                        error:nil];
        float *p = (float *)a.dataPointer;
        memcpy(p, in, sizeof in);
        MLDictionaryFeatureProvider *fp =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"history" : a} error:nil];
        id<MLFeatureProvider> r = fp ? [_motion predictionFromFeatures:fp error:nil] : nil;
        MLMultiArray *m = [r featureValueForName:@"motion"].multiArrayValue;
        if (m && m.count >= LUMA_MOTION_OUT) {
            for (int i = 0; i < LUMA_MOTION_OUT; i++) out[i] = m[i].floatValue;
            done = YES;
        }
    }
    if (!done) luma_motion_const_velocity(in, out);
    luma_motion_decode(latest, _aspect, out, pred, sigma);
}

- (void)process:(CVPixelBufferRef)pb time:(double)t {
    size_t W = CVPixelBufferGetWidth(pb), H = CVPixelBufferGetHeight(pb);
    _aspect = (double)W / (double)H;
    _cam.min_f = _minCrop;
    _frame++;
    if (!_target && t - _lastDetect > 0.5) {
        _lastDetect = t;
        [self autoSelect:pb];
    }
    BOOL seen = NO;
    luma_box box = {0};
    if (_target && (_frame % 2 == 0 || !_tracking)) {  // the tracker at 15 Hz is plenty
        VNTrackObjectRequest *r = [[VNTrackObjectRequest alloc] initWithDetectedObjectObservation:_target];
        r.trackingLevel = VNRequestTrackingLevelAccurate;
        NSError *error = nil;
        if ([_sequence performRequests:@[ r ] onCVPixelBuffer:pb error:&error]) {
            VNDetectedObjectObservation *o = r.results.firstObject;
            if (o && o.confidence > 0.3) {
                _target = o;
                _misses = 0;
                CGRect b = o.boundingBox;
                _subject = CGRectMake(b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height);
                box = (luma_box){CGRectGetMidX(_subject), CGRectGetMidY(_subject), _subject.size.width, _subject.size.height};
                luma_track_push(&_track, box, t);
                seen = YES;
            } else if (++_misses > 20) {  // ~1.3 s without the subject: look for one again
                [self clear];
            }
        }
    } else if (_tracking && _track.n) {
        box = _track.box[_track.n - 1];
        seen = t - _track.t[_track.n - 1] < 0.15;
    }
    _tracking = _target != nil;
    luma_box pred[LUMA_MOTION_H];
    double sigma[LUMA_MOTION_H];
    if (seen) [self predictFrom:&box time:t pred:pred sigma:sigma];
    luma_follow_step(&_cam, seen, seen ? &box : NULL, pred, sigma, _aspect, t);
}

- (CGRect)cropInPixels:(CGSize)size {
    double w = _cam.f * size.width, h = _cam.f * size.height;
    double x = _cam.cx * size.width - w / 2, yTop = _cam.cy * size.height - h / 2;
    return CGRectMake(x, size.height - yTop - h, w, h);
}
@end

#pragma mark - Recorder (the crop -> HEVC file -> Photos)

@interface LFRecorder : NSObject
- (BOOL)startAt:(NSURL *)url size:(CGSize)size audio:(BOOL)audio;
- (void)appendVideo:(CVPixelBufferRef)pb crop:(CGRect)crop time:(CMTime)t;
- (void)appendAudio:(CMSampleBufferRef)sb;
- (void)finish:(void (^)(NSURL *url, BOOL ok))done;
@property(nonatomic, readonly) BOOL recording;
@property(nonatomic, readonly) unsigned frames;
@end

@implementation LFRecorder {
    AVAssetWriter *_writer;
    AVAssetWriterInput *_video, *_audio;
    AVAssetWriterInputPixelBufferAdaptor *_adaptor;
    CIContext *_ci;
    CGSize _size;
    BOOL _started;
}

- (BOOL)startAt:(NSURL *)url size:(CGSize)size audio:(BOOL)audio {
    [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
    NSError *error = nil;
    _writer = [[AVAssetWriter alloc] initWithURL:url fileType:AVFileTypeQuickTimeMovie error:&error];
    if (!_writer) return NO;
    _size = size;
    NSDictionary *settings = nil;
    for (NSString *codec in @[ AVVideoCodecTypeHEVC, AVVideoCodecTypeH264 ]) {  // H.264 where HEVC is missing
        settings = @{
            AVVideoCodecKey : codec, AVVideoWidthKey : @(size.width), AVVideoHeightKey : @(size.height),
            AVVideoCompressionPropertiesKey : @{AVVideoAverageBitRateKey : @(12000000)}
        };
        if ([_writer canApplyOutputSettings:settings forMediaType:AVMediaTypeVideo]) break;
    }
    _video = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeVideo outputSettings:settings];
    _video.expectsMediaDataInRealTime = YES;
    _adaptor = [AVAssetWriterInputPixelBufferAdaptor
        assetWriterInputPixelBufferAdaptorWithAssetWriterInput:_video
                                   sourcePixelBufferAttributes:@{
                                       (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
                                       (id)kCVPixelBufferWidthKey : @(size.width),
                                       (id)kCVPixelBufferHeightKey : @(size.height),
                                       (id)kCVPixelBufferIOSurfacePropertiesKey : @{}
                                   }];
    if (![_writer canAddInput:_video]) return NO;
    [_writer addInput:_video];
    if (audio) {
        _audio = [AVAssetWriterInput assetWriterInputWithMediaType:AVMediaTypeAudio
                                                    outputSettings:@{
                                                        AVFormatIDKey : @(kAudioFormatMPEG4AAC),
                                                        AVNumberOfChannelsKey : @1,
                                                        AVSampleRateKey : @44100,
                                                        AVEncoderBitRateKey : @96000
                                                    }];
        _audio.expectsMediaDataInRealTime = YES;
        if ([_writer canAddInput:_audio]) [_writer addInput:_audio];
        else _audio = nil;
    }
    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    _ci = [CIContext contextWithOptions:@{kCIContextWorkingColorSpace : (__bridge id)srgb}];
    CGColorSpaceRelease(srgb);
    _started = NO;
    _frames = 0;
    _recording = [_writer startWriting];
    return _recording;
}

- (void)appendVideo:(CVPixelBufferRef)pb crop:(CGRect)crop time:(CMTime)t {
    if (!_recording) return;
    if (!_started) {
        [_writer startSessionAtSourceTime:t];
        _started = YES;
    }
    if (!_video.readyForMoreMediaData || !_adaptor.pixelBufferPool) return;  // drop a frame rather than stall
    CVPixelBufferRef out = NULL;
    if (CVPixelBufferPoolCreatePixelBuffer(NULL, _adaptor.pixelBufferPool, &out) != kCVReturnSuccess) return;
    CIImage *img = [[CIImage imageWithCVPixelBuffer:pb] imageByCroppingToRect:crop];
    CGAffineTransform tf = CGAffineTransformMakeTranslation(-crop.origin.x, -crop.origin.y);
    tf = CGAffineTransformConcat(tf, CGAffineTransformMakeScale(_size.width / crop.size.width, _size.height / crop.size.height));
    [_ci render:[img imageByApplyingTransform:tf] toCVPixelBuffer:out];
    if ([_adaptor appendPixelBuffer:out withPresentationTime:t]) _frames++;
    CVPixelBufferRelease(out);
}

- (void)appendAudio:(CMSampleBufferRef)sb {
    if (_recording && _started && _audio.readyForMoreMediaData) [_audio appendSampleBuffer:sb];
}

- (void)finish:(void (^)(NSURL *, BOOL))done {
    if (!_recording) {
        done(nil, NO);
        return;
    }
    _recording = NO;
    [_video markAsFinished];
    [_audio markAsFinished];
    AVAssetWriter *w = _writer;
    unsigned frames = _frames;
    [w finishWritingWithCompletionHandler:^{
        done(w.outputURL, w.status == AVAssetWriterStatusCompleted && frames > 0);
    }];
}
@end

#pragma mark - The screen

@interface LFViewController : UIViewController <AVCaptureVideoDataOutputSampleBufferDelegate,
                                                AVCaptureAudioDataOutputSampleBufferDelegate>
@end

@implementation LFViewController {
    AVCaptureSession *_session;
    AVCaptureVideoPreviewLayer *_preview;
    UIView *_stage;  // 9:16, holds the preview zoomed to the crop
    CAShapeLayer *_box;
    UILabel *_status, *_hint, *_clock;
    UIButton *_record, *_close;
    dispatch_queue_t _queue, _audioQueue;
    LFEngine *_engine;
    LFRecorder *_recorder;
    os_unfair_lock _lock;  // guards _recorder state across the two queues
    CVPixelBufferRef _lastFrame;
    CGSize _frameSize;
    double _recordStart;
}

- (void)viewDidLoad {
    [super viewDidLoad];
    _lock = OS_UNFAIR_LOCK_INIT;
    self.view.backgroundColor = UIColor.blackColor;
    _engine = [[LFEngine alloc] init];
    _recorder = [[LFRecorder alloc] init];
    _queue = dispatch_queue_create("com.example.LumaFix.follow", DISPATCH_QUEUE_SERIAL);
    _audioQueue = dispatch_queue_create("com.example.LumaFix.follow.audio", DISPATCH_QUEUE_SERIAL);

    _stage = [[UIView alloc] init];
    _stage.clipsToBounds = YES;
    _stage.backgroundColor = [UIColor colorWithWhite:0.06 alpha:1];
    [self.view addSubview:_stage];
    _box = [CAShapeLayer layer];
    _box.strokeColor = [UIColor colorWithRed:1 green:0.84 blue:0.3 alpha:0.9].CGColor;
    _box.fillColor = UIColor.clearColor.CGColor;
    _box.lineWidth = 2;
    [_stage.layer addSublayer:_box];
    [_stage addGestureRecognizer:[[UITapGestureRecognizer alloc] initWithTarget:self action:@selector(tapped:)]];

    _status = [self label:18 weight:UIFontWeightSemibold];
    _status.text = @"跟拍 · 寻找主体…";
    _hint = [self label:22 weight:UIFontWeightBold];
    _hint.textColor = [UIColor colorWithRed:1 green:0.84 blue:0.3 alpha:1];
    _clock = [self label:15 weight:UIFontWeightMedium];
    _clock.font = [UIFont monospacedDigitSystemFontOfSize:15 weight:UIFontWeightMedium];

    _record = [UIButton buttonWithType:UIButtonTypeCustom];
    _record.layer.cornerRadius = 36;
    _record.layer.borderWidth = 5;
    _record.layer.borderColor = UIColor.whiteColor.CGColor;
    _record.backgroundColor = [UIColor colorWithRed:0.95 green:0.23 blue:0.2 alpha:1];
    _record.accessibilityLabel = @"开始跟拍录像";
    [_record addTarget:self action:@selector(toggleRecord) forControlEvents:UIControlEventTouchUpInside];
    [self.view addSubview:_record];

    _close = [UIButton buttonWithType:UIButtonTypeSystem];
    [_close setTitle:@"完成" forState:UIControlStateNormal];
    _close.titleLabel.font = [UIFont systemFontOfSize:17 weight:UIFontWeightSemibold];
    [_close setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
    [_close addTarget:self action:@selector(closeTapped) forControlEvents:UIControlEventTouchUpInside];
    [self.view addSubview:_close];

    [self configureSession];
}

- (UILabel *)label:(CGFloat)size weight:(UIFontWeight)w {
    UILabel *l = [[UILabel alloc] init];
    l.font = [UIFont systemFontOfSize:size weight:w];
    l.textColor = UIColor.whiteColor;
    l.textAlignment = NSTextAlignmentCenter;
    l.numberOfLines = 2;
    l.shadowColor = [UIColor colorWithWhite:0 alpha:0.6];
    l.shadowOffset = CGSizeMake(0, 1);
    [self.view addSubview:l];
    return l;
}

- (void)viewDidLayoutSubviews {
    [super viewDidLayoutSubviews];
    UIEdgeInsets s = self.view.safeAreaInsets;
    CGRect b = self.view.bounds;
    CGFloat w = b.size.width, h = w * 16 / 9;
    _stage.frame = CGRectMake(0, MAX(s.top + 44, (b.size.height - h) / 2 - 20), w, h);
    _preview.frame = _stage.bounds;
    _status.frame = CGRectMake(16, s.top + 6, w - 32, 32);
    _clock.frame = CGRectMake(16, CGRectGetMaxY(_stage.frame) - 34, w - 32, 24);
    _hint.frame = CGRectMake(16, CGRectGetMidY(_stage.frame) - 30, w - 32, 60);
    _record.frame = CGRectMake(w / 2 - 36, b.size.height - s.bottom - 96, 72, 72);
    _close.frame = CGRectMake(w - 92, b.size.height - s.bottom - 78, 76, 36);
}

- (UIStatusBarStyle)preferredStatusBarStyle { return UIStatusBarStyleLightContent; }

- (void)viewWillAppear:(BOOL)animated {
    [super viewWillAppear:animated];
    gFollowOpen = YES;
    LCCancel();  // a tap-to-compose guide does not belong on this screen
    gEntry.hidden = YES;  // the entry button floats above the app; not above this screen
}

- (void)viewDidDisappear:(BOOL)animated {
    [super viewDidDisappear:animated];
    gFollowOpen = NO;
    LFPlaceEntry();
}

- (void)configureSession {
    dispatch_async(_queue, ^{
        AVCaptureDevice *cam = [AVCaptureDevice defaultDeviceWithDeviceType:AVCaptureDeviceTypeBuiltInWideAngleCamera
                                                                 mediaType:AVMediaTypeVideo
                                                                  position:AVCaptureDevicePositionBack];
        AVCaptureDeviceInput *in = cam ? [AVCaptureDeviceInput deviceInputWithDevice:cam error:nil] : nil;
        if (!in) {
            dispatch_async(dispatch_get_main_queue(), ^{ self->_status.text = @"跟拍 · 没有可用的后置相机"; });
            os_log(gLumaLog, "LumaFollow: no back camera (simulator?)");
            return;
        }
        AVCaptureSession *session = [[AVCaptureSession alloc] init];
        [session beginConfiguration];
        BOOL uhd = [session canSetSessionPreset:AVCaptureSessionPreset3840x2160];
        session.sessionPreset = uhd ? AVCaptureSessionPreset3840x2160 : AVCaptureSessionPreset1920x1080;
        self->_engine.minCrop = uhd ? 0.5 : 0.75;  // keep the 1080p output close to native resolution
        if ([session canAddInput:in]) [session addInput:in];
        AVCaptureVideoDataOutput *out = [[AVCaptureVideoDataOutput alloc] init];
        out.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)};
        out.alwaysDiscardsLateVideoFrames = YES;
        [out setSampleBufferDelegate:self queue:self->_queue];
        if ([session canAddOutput:out]) [session addOutput:out];
        AVCaptureConnection *c = [out connectionWithMediaType:AVMediaTypeVideo];
        if ([c isVideoRotationAngleSupported:90]) c.videoRotationAngle = 90;  // portrait buffers
        if (c.isVideoStabilizationSupported) c.preferredVideoStabilizationMode = AVCaptureVideoStabilizationModeStandard;
        if ([AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized) {
            AVCaptureDevice *mic = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeAudio];
            AVCaptureDeviceInput *min = mic ? [AVCaptureDeviceInput deviceInputWithDevice:mic error:nil] : nil;
            if (min && [session canAddInput:min]) {
                [session addInput:min];
                AVCaptureAudioDataOutput *aout = [[AVCaptureAudioDataOutput alloc] init];
                [aout setSampleBufferDelegate:self queue:self->_audioQueue];
                if ([session canAddOutput:aout]) [session addOutput:aout];
            }
        }
        [session commitConfiguration];
        self->_session = session;
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_preview = [AVCaptureVideoPreviewLayer layerWithSession:session];
            self->_preview.videoGravity = AVLayerVideoGravityResizeAspect;
            if ([self->_preview.connection isVideoRotationAngleSupported:90]) self->_preview.connection.videoRotationAngle = 90;
            self->_preview.frame = self->_stage.bounds;
            [self->_stage.layer insertSublayer:self->_preview atIndex:0];
        });
        [session startRunning];
        os_log(gLumaLog, "LumaFollow: session running (%{public}s, motion model %d)", uhd ? "4K" : "1080p",
               self->_engine.usesModel);
    });
}

- (void)captureOutput:(AVCaptureOutput *)output didOutputSampleBuffer:(CMSampleBufferRef)sb
       fromConnection:(AVCaptureConnection *)connection {
    if ([output isKindOfClass:[AVCaptureAudioDataOutput class]]) {
        os_unfair_lock_lock(&_lock);
        [_recorder appendAudio:sb];
        os_unfair_lock_unlock(&_lock);
        return;
    }
    CVPixelBufferRef pb = CMSampleBufferGetImageBuffer(sb);
    if (!pb) return;
    CMTime pts = CMSampleBufferGetPresentationTimeStamp(sb);
    double t = CMTimeGetSeconds(pts);
    @autoreleasepool {
        [_engine process:pb time:t];
    }
    if (_lastFrame) CVPixelBufferRelease(_lastFrame);
    _lastFrame = CVPixelBufferRetain(pb);
    _frameSize = CGSizeMake(CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb));
    CGRect crop = [_engine cropInPixels:_frameSize];
    os_unfair_lock_lock(&_lock);
    [_recorder appendVideo:pb crop:crop time:pts];
    os_unfair_lock_unlock(&_lock);
    luma_follow cam = _engine.cam;
    CGRect subject = _engine.subject;
    BOOL tracking = _engine.tracking;
    dispatch_async(dispatch_get_main_queue(), ^{ [self showCam:cam subject:subject tracking:tracking]; });
}

/// The preview shows exactly what is recorded: the layer is zoomed and moved to the crop.
- (void)showCam:(luma_follow)cam subject:(CGRect)subject tracking:(BOOL)tracking {
    CGSize v = _stage.bounds.size;
    double s = 1.0 / cam.f;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    CGAffineTransform tf = CGAffineTransformMakeScale(s, s);
    tf = CGAffineTransformTranslate(tf, (0.5 - cam.cx) * v.width, (0.5 - cam.cy) * v.height);
    _preview.affineTransform = tf;
    if (tracking) {
        CGRect r = CGRectMake(((subject.origin.x - cam.cx) * s + 0.5) * v.width, ((subject.origin.y - cam.cy) * s + 0.5) * v.height,
                              subject.size.width * s * v.width, subject.size.height * s * v.height);
        _box.path = [UIBezierPath bezierPathWithRoundedRect:r cornerRadius:6].CGPath;
    } else {
        _box.path = nil;
    }
    [CATransaction commit];
    _status.text = tracking ? [NSString stringWithFormat:@"跟拍中 · %.1f×", 1.0 / cam.f] : @"跟拍 · 点画面选择要跟的人或物";
    NSString *hint = @"";
    if (cam.hint_x < 0) hint = @"← 向左转动手机";
    if (cam.hint_x > 0) hint = @"向右转动手机 →";
    if (cam.hint_y < 0) hint = [hint stringByAppendingString:hint.length ? @"\n↑ 抬高" : @"↑ 抬高手机"];
    if (cam.hint_y > 0) hint = [hint stringByAppendingString:hint.length ? @"\n↓ 放低" : @"↓ 放低手机"];
    _hint.text = hint;
    if (_recorder.recording) {
        int sec = (int)(LFNow() - _recordStart);
        _clock.text = [NSString stringWithFormat:@"● %02d:%02d", sec / 60, sec % 60];
    }
}

- (void)tapped:(UITapGestureRecognizer *)g {
    CGPoint p = [g locationInView:_stage];
    CGSize v = _stage.bounds.size;
    luma_follow cam = _engine.cam;
    // the view shows the crop: back to frame fractions
    double fx = cam.cx + (p.x / v.width - 0.5) * cam.f, fy = cam.cy + (p.y / v.height - 0.5) * cam.f;
    dispatch_async(_queue, ^{
        CGRect box = CGRectMake(fx - 0.09, fy - 0.14, 0.18, 0.28);
        if (self->_lastFrame) {  // a detected person / animal under the finger, if any
            VNDetectHumanRectanglesRequest *humans = [[VNDetectHumanRectanglesRequest alloc] init];
            humans.upperBodyOnly = NO;
            VNRecognizeAnimalsRequest *animals = [[VNRecognizeAnimalsRequest alloc] init];
            VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithCVPixelBuffer:self->_lastFrame options:@{}];
            if ([h performRequests:@[ humans, animals ] error:nil]) {
                NSMutableArray *all = [NSMutableArray arrayWithArray:humans.results ?: @[]];
                [all addObjectsFromArray:animals.results ?: @[]];
                for (VNDetectedObjectObservation *o in all) {
                    CGRect b = o.boundingBox;
                    CGRect tl = CGRectMake(b.origin.x, 1 - b.origin.y - b.size.height, b.size.width, b.size.height);
                    if (CGRectContainsPoint(tl, CGPointMake(fx, fy))) box = tl;
                }
            }
        }
        [self->_engine selectBox:box];
    });
}

- (void)toggleRecord {
    os_unfair_lock_lock(&_lock);
    BOOL recording = _recorder.recording;
    os_unfair_lock_unlock(&_lock);
    if (!recording) {
        if (!_session.isRunning) return;
        NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:@"luma-follow.mov"]];
        BOOL audio = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio] == AVAuthorizationStatusAuthorized;
        os_unfair_lock_lock(&_lock);
        BOOL ok = [_recorder startAt:url size:CGSizeMake(1080, 1920) audio:audio];
        os_unfair_lock_unlock(&_lock);
        if (!ok) return;
        _recordStart = LFNow();
        _record.layer.cornerRadius = 12;
        _record.transform = CGAffineTransformMakeScale(0.6, 0.6);
        _record.accessibilityLabel = @"停止跟拍录像";
        _close.enabled = NO;
        return;
    }
    os_unfair_lock_lock(&_lock);
    LFRecorder *r = _recorder;
    _recorder = [[LFRecorder alloc] init];
    os_unfair_lock_unlock(&_lock);
    _record.layer.cornerRadius = 36;
    _record.transform = CGAffineTransformIdentity;
    _record.accessibilityLabel = @"开始跟拍录像";
    _clock.text = @"正在保存…";
    [r finish:^(NSURL *url, BOOL ok) {
        if (!ok) {
            dispatch_async(dispatch_get_main_queue(), ^{
                self->_clock.text = @"未录成视频";
                self->_close.enabled = YES;
            });
            return;
        }
        [[PHPhotoLibrary sharedPhotoLibrary]
            performChanges:^{ [PHAssetChangeRequest creationRequestForAssetFromVideoAtFileURL:url]; }
         completionHandler:^(BOOL saved, NSError *error) {
             dispatch_async(dispatch_get_main_queue(), ^{
                 self->_clock.text = saved ? @"跟拍视频已存入照片" : @"无法存入照片";
                 self->_close.enabled = YES;
             });
             [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
         }];
    }];
}

- (void)closeTapped {
    AVCaptureSession *s = _session;
    dispatch_async(_queue, ^{ [s stopRunning]; });  // the app's own session resumes after ours stops
    [self dismissViewControllerAnimated:YES completion:nil];
}

- (void)dealloc {
    if (_lastFrame) CVPixelBufferRelease(_lastFrame);
}
@end

#pragma mark - Entry button (its own small window above the app's UI)

static void LFOpen(void) {
    UIWindowScene *scene = gEntry.windowScene;
    if (!scene)
        for (UIScene *sc in UIApplication.sharedApplication.connectedScenes)
            if ([sc isKindOfClass:[UIWindowScene class]]) scene = (UIWindowScene *)sc;
    UIViewController *root = nil;
    for (UIWindow *w in scene.windows)
        if (w != gEntry && w.isKeyWindow) root = w.rootViewController;
    if (!root)
        for (UIWindow *w in scene.windows)
            if (w != gEntry && w.rootViewController) root = w.rootViewController;
    while (root.presentedViewController) root = root.presentedViewController;
    if (!root || [root isKindOfClass:[LFViewController class]]) return;
    LFViewController *vc = [[LFViewController alloc] init];
    vc.modalPresentationStyle = UIModalPresentationFullScreen;
    [root presentViewController:vc animated:YES completion:nil];
}

@interface LFEntryTarget : NSObject
@end
@implementation LFEntryTarget
+ (void)open { LFOpen(); }
@end

/// Finds an accessibility element by label in the app's windows (SwiftUI exposes its
/// texts this way), returning its frame in screen coordinates.
static BOOL LFFindLabel(id node, NSString *label, int depth, CGRect *frame) {
    if (!node || depth > 40) return NO;
    if ([node respondsToSelector:@selector(accessibilityLabel)]) {
        NSString *l = [node accessibilityLabel];
        if ([l isEqualToString:label]) {
            *frame = [node accessibilityFrame];
            return !CGRectIsEmpty(*frame);
        }
    }
    NSArray *kids = nil;
    if ([node respondsToSelector:@selector(accessibilityElements)]) kids = [node accessibilityElements];
    if (!kids.count && [node respondsToSelector:@selector(accessibilityElementCount)]) {
        NSInteger n = [node accessibilityElementCount];
        if (n > 0 && n != NSNotFound) {
            NSMutableArray *a = [NSMutableArray array];
            for (NSInteger i = 0; i < n && i < 200; i++) {
                id e = [node accessibilityElementAtIndex:i];
                if (e) [a addObject:e];
            }
            kids = a;
        }
    }
    if (!kids.count && [node isKindOfClass:[UIView class]]) kids = [(UIView *)node subviews];
    for (id k in kids)
        if (LFFindLabel(k, label, depth + 1, frame)) return YES;
    return NO;
}

/// Where 跟拍 goes: one more slot after RAW in the app's mode bar (视频 拍照 人像 RAW), with the
/// same spacing; else the slot measured on the iPhone 11 simulator.
static CGRect LFEntryFrame(UIWindowScene *scene, BOOL *found) {
    *found = NO;
    CGRect screen = scene.coordinateSpace.bounds;
    UIWindow *app = nil;
    for (UIWindow *w in scene.windows)
        if (w != gEntry && w.rootViewController) app = w;
    CGRect raw, portrait;
    CGSize size = CGSizeMake(56, 36);
    if (app && LFFindLabel(app, @"RAW", 0, &raw) && LFFindLabel(app, @"人像", 0, &portrait) &&
        CGRectGetMidX(raw) > CGRectGetMidX(portrait)) {
        double step = CGRectGetMidX(raw) - CGRectGetMidX(portrait);
        double x = CGRectGetMidX(raw) + step;
        *found = YES;
        if (x + size.width / 2 <= screen.size.width - 2)
            return CGRectMake(x - size.width / 2, CGRectGetMidY(raw) - size.height / 2, size.width, size.height);
    }
    UIEdgeInsets safe = app ? app.safeAreaInsets : UIEdgeInsetsZero;
    double y = screen.size.height - safe.bottom - 119;
    return CGRectMake(screen.size.width / 2 + 145 - size.width / 2, y - size.height / 2, size.width, size.height);
}

static UIButton *gEntryButton;
static BOOL gModeBarSeen;

/// Shows the button only on the camera screen: hidden while the app presents another screen,
/// and (once the mode bar has been found) while the mode bar is not on screen.
static void LFPlaceEntry(void) {
    UIWindowScene *scene = gEntry.windowScene;
    if (!scene || gFollowOpen) return;
    BOOL found;
    CGRect f = LFEntryFrame(scene, &found);
    gModeBarSeen |= found;
    UIViewController *cover = nil;  // a screen the app put over the camera (popovers such as tips do not count)
    for (UIWindow *w in scene.windows) {
        UIViewController *p = w == gEntry ? nil : w.rootViewController.presentedViewController;
        if (p && p.modalPresentationStyle != UIModalPresentationPopover) cover = p;
    }
    BOOL hide = cover != nil || (gModeBarSeen && !found);
    if (hide != gEntry.hidden)
        os_log(gLumaLog, "LumaFollow: entry %{public}s (%{public}s)", hide ? "hidden" : "shown",
               cover ? class_getName([cover class]) : (gModeBarSeen && !found) ? "mode bar gone" : "camera screen");
    gEntry.hidden = hide;
    if (!CGRectEqualToRect(f, gEntry.frame)) {
        gEntry.frame = f;
        gEntryButton.frame = CGRectMake(0, 0, f.size.width, f.size.height);
    }
}

static void LFInstallEntry(UIWindowScene *scene) {
    if (gEntry || !scene) return;
    BOOL found;
    CGRect frame = LFEntryFrame(scene, &found);
    gModeBarSeen = found;
    gEntry = [[UIWindow alloc] initWithWindowScene:scene];
    gEntry.frame = frame;
    gEntry.windowLevel = UIWindowLevelNormal + 1;
    gEntry.backgroundColor = UIColor.clearColor;
    UIViewController *vc = [[UIViewController alloc] init];
    vc.view.backgroundColor = UIColor.clearColor;
    gEntry.rootViewController = vc;
    UIButton *b = [UIButton buttonWithType:UIButtonTypeCustom];
    b.frame = CGRectMake(0, 0, frame.size.width, frame.size.height);
    [b setTitle:@"跟拍" forState:UIControlStateNormal];
    // looks like the app's own mode names (unselected)
    b.titleLabel.font = [UIFont systemFontOfSize:17 weight:UIFontWeightSemibold];
    [b setTitleColor:[UIColor colorWithWhite:0.6 alpha:1] forState:UIControlStateNormal];
    [b setTitleColor:[UIColor colorWithRed:1 green:0.8 blue:0.04 alpha:1] forState:UIControlStateHighlighted];
    b.accessibilityLabel = @"跟拍模式";
    [b addTarget:[LFEntryTarget class] action:@selector(open) forControlEvents:UIControlEventTouchUpInside];
    [vc.view addSubview:b];
    gEntryButton = b;
    gEntry.hidden = NO;
    // the app lays out after launch and on rotation of its own sheets: keep the slot in step
    [NSTimer scheduledTimerWithTimeInterval:1.5 repeats:YES block:^(NSTimer *t) { LFPlaceEntry(); }];
    os_log(gLumaLog, "LumaFollow: entry button at %{public}@ (mode bar %{public}s)", NSStringFromCGRect(frame),
           found ? "found" : "not found, measured slot");
}

#pragma mark - Self test (simulator CI): a moving square, tracked, predicted, reframed, recorded

static CVPixelBufferRef LFSyntheticFrame(double t, size_t W, size_t H, CGRect *truth) {
    CVPixelBufferRef pb = NULL;
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    CVPixelBufferCreate(NULL, W, H, kCVPixelFormatType_32BGRA, (__bridge CFDictionaryRef)attrs, &pb);
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *base = CVPixelBufferGetBaseAddress(pb);
    size_t row = CVPixelBufferGetBytesPerRow(pb);
    for (size_t y = 0; y < H; y++) {  // a textured background (the tracker needs some)
        uint8_t *p = base + y * row;
        for (size_t x = 0; x < W; x++) {
            uint8_t v = (uint8_t)(40 + ((x / 24 + y / 24) % 2) * 25);
            p[4 * x] = v; p[4 * x + 1] = v; p[4 * x + 2] = v; p[4 * x + 3] = 255;
        }
    }
    // the subject: walks right and back, bobbing a little
    double cx = 0.3 + 0.35 * sin(t * 0.9), cy = 0.55 + 0.03 * sin(t * 5.0);
    double w = 0.16, h = 0.16 * W / H * 1.6;
    *truth = CGRectMake(cx - w / 2, cy - h / 2, w, h);
    size_t x0 = (size_t)((cx - w / 2) * W), x1 = (size_t)((cx + w / 2) * W);
    size_t y0 = (size_t)((cy - h / 2) * H), y1 = (size_t)((cy + h / 2) * H);
    for (size_t y = y0; y < y1 && y < H; y++) {
        uint8_t *p = base + y * row;
        for (size_t x = x0; x < x1 && x < W; x++) {
            BOOL stripe = ((x - x0) / 10) % 2;
            p[4 * x] = stripe ? 40 : 230; p[4 * x + 1] = stripe ? 160 : 200; p[4 * x + 2] = 250; p[4 * x + 3] = 255;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

static void LFSelfTest(void) {
    LFEngine *e = [[LFEngine alloc] init];
    LFRecorder *rec = [[LFRecorder alloc] init];
    NSURL *url = [NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:@"luma-follow-test.mov"]];
    BOOL started = [rec startAt:url size:CGSizeMake(360, 640) audio:NO];
    size_t W = 540, H = 960;
    int frames = 90, tracked = 0, inside = 0, ahead = 0, moving = 0;
    double err = 0;
    for (int i = 0; i < frames; i++) {
        double t = i / 30.0;
        CGRect truth;
        CVPixelBufferRef pb = LFSyntheticFrame(t, W, H, &truth);
        if (i == 0) [e selectBox:truth];
        @autoreleasepool {
            [e process:pb time:t];
        }
        luma_follow cam = e.cam;
        CGRect s = e.subject;
        if (e.tracking) {
            tracked++;
            err += fabs(CGRectGetMidX(s) - CGRectGetMidX(truth)) + fabs(CGRectGetMidY(s) - CGRectGetMidY(truth));
        }
        double half = cam.f / 2;
        if (CGRectGetMinX(truth) >= cam.cx - half - 0.01 && CGRectGetMaxX(truth) <= cam.cx + half + 0.01) inside++;
        double vx = 0.35 * 0.9 * cos(t * 0.9);
        if (i > 30 && fabs(vx) > 0.15) {
            moving++;
            if ((cam.cx - CGRectGetMidX(truth)) * vx > 0) ahead++;  // the crop leads the subject
        }
        CMTime pts = CMTimeMake(i, 30);
        [rec appendVideo:pb crop:[e cropInPixels:CGSizeMake(W, H)] time:pts];
        CVPixelBufferRelease(pb);
        if (started) usleep(5000);
    }
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    __block BOOL wrote = NO;
    __block long long bytes = 0;
    [rec finish:^(NSURL *u, BOOL ok) {
        wrote = ok;
        bytes = [[[NSFileManager defaultManager] attributesOfItemAtPath:u.path error:nil] fileSize];
        dispatch_semaphore_signal(sem);
    }];
    dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC));
    BOOL ok = tracked >= frames * 0.8 && inside >= frames * 0.8 && (moving == 0 || ahead >= moving * 0.5) && wrote;
    os_log(gLumaLog, "LumaFix follow selftest: %{public}s tracked %d/%d, mean error %.3f, subject in crop %d/%d, crop "
           "leads %d/%d moving frames, motion model %d, video %d (%lld bytes)",
           ok ? "ok" : "FAILED", tracked, frames, tracked ? err / tracked : 0, inside, frames, ahead, moving,
           e.usesModel, wrote, bytes);
}

#pragma mark - Install

static void LFInstallAnyScene(void) {
    for (UIScene *sc in UIApplication.sharedApplication.connectedScenes)
        if ([sc isKindOfClass:[UIWindowScene class]] && ((UIWindowScene *)sc).windows.count) LFInstallEntry((UIWindowScene *)sc);
}

void LFInstall(void) {
    // The scene only becomes "active" once nothing covers it (the camera permission alert does at
    // first launch), so install as soon as the app's window is visible, and check a few times.
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:UISceneDidActivateNotification object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification *n) {
                    if ([n.object isKindOfClass:[UIWindowScene class]]) LFInstallEntry(n.object);
                }];
    [nc addObserverForName:UIWindowDidBecomeVisibleNotification object:nil queue:NSOperationQueue.mainQueue
                usingBlock:^(NSNotification *n) {
                    UIWindow *w = n.object;
                    if (w != gEntry && w.rootViewController && w.windowScene) LFInstallEntry(w.windowScene);
                }];
    for (int i = 1; i <= 5; i++)
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(i * 1.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            LFInstallAnyScene();
        });
    NSDictionary *env = NSProcessInfo.processInfo.environment;
    if ([env[@"LUMAFIX_SELFTEST"] isEqualToString:@"1"])
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 12 * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool { LFSelfTest(); } });
    if ([env[@"LUMAFIX_OPEN_FOLLOW"] length]) {  // CI: open the screen for a screenshot
        double delay = [env[@"LUMAFIX_OPEN_FOLLOW"] doubleValue];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(delay * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
            LFOpen();
        });
    }
}
