// LumaFix.dylib — runtime fixes injected into Luma 0.12 (LC_LOAD_WEAK_DYLIB,
// added by patch_ipa.py). Compiled with -fno-objc-arc: every hook follows the
// ownership of the method it replaces.
//
// What it changes (only for calls made from the app's own code):
//   1. Scene labels  -[VNClassificationObservation identifier] returns a
//      canonical identifier so 0.12's substring matcher only fires on whole
//      words; -[VNClassifyImageRequest results] drops the labels of the losing
//      keyword group (scenery / food / city) so a weak "plant" can no longer
//      beat a strong "food" just because scenery is checked first.
//      If the app bundle contains LumaScene.mlmodelc (training/hf), it runs
//      alongside the app's classification request and decides the group when
//      it is confident; e.g. an indoor frame keeps no scenery keywords at all.
//   2. Capture       plain -[AVCapturePhotoSettings init] and the RAW+processed
//      constructor use HEVC instead of JPEG (10-bit, P3, HDR gain map from the
//      camera pipeline; "keep original" saves that file untouched).
//   3. Processing    a CIContext created with an sRGB working space gets
//      extended sRGB + half-float instead, so Display P3 colours are not
//      clipped while the 0.12 looks keep their sRGB-space maths.
//   4. Output        the full-size export render uses 16-bit Display P3
//      instead of 8-bit sRGB (the binary patch switches the container from
//      JPEG to HEIC).
// Everything else in 0.12 is unchanged.

#import <AVFoundation/AVFoundation.h>
#import <CoreML/CoreML.h>
#import <CoreImage/CoreImage.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <objc/runtime.h>
#import <os/log.h>

#include "LumaLabels.h"

#if __has_feature(objc_arc)
#error "LumaFix.m must be compiled with -fno-objc-arc"
#endif

static os_log_t gLog;
static const struct mach_header *gAppHeader;

/// True when the hooked method was called from the main executable, so
/// Apple's own internal calls are left alone. `objc_msgSend` tail-calls the
/// IMP, so the return address is the app's call site.
static BOOL CalledFromApp(const void *returnAddress) {
    Dl_info info;
    if (!gAppHeader || !dladdr(returnAddress, &info)) return NO;
    return info.dli_fbase == (void *)gAppHeader;
}
#define FROM_APP CalledFromApp(__builtin_return_address(0))

/// Replaces `sel` on exactly `cls` (adding an override when the method is
/// inherited) and returns the implementation to call through to.
static IMP Hook(Class cls, SEL sel, IMP replacement) {
    if (!cls) return NULL;
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) {
        os_log_error(gLog, "LumaFix: %{public}s has no %{public}s", class_getName(cls), sel_getName(sel));
        return NULL;
    }
    IMP original = method_getImplementation(m);
    if (!class_addMethod(cls, sel, replacement, method_getTypeEncoding(m)))
        original = method_setImplementation(m, replacement);
    return original;
}

static BOOL IsSRGB(CGColorSpaceRef space) {
    if (!space) return NO;
    CFStringRef name = CGColorSpaceCopyName(space);
    BOOL result = name && CFEqual(name, kCGColorSpaceSRGB);
    if (name) CFRelease(name);
    return result;
}

#pragma mark - 1. Scene labels

static IMP gIdentifier;
static IMP gResults;

static NSString *OriginalIdentifier(id observation) {
    if (!gIdentifier) return [(VNClassificationObservation *)observation identifier];
    return ((NSString * (*)(id, SEL)) gIdentifier)(observation, @selector(identifier));
}

static NSString *Luma_identifier(id self, SEL _cmd) {
    NSString *original = OriginalIdentifier(self);
    if (!original || !FROM_APP) return original;
    const char *utf8 = original.UTF8String;
    char canonical[256];
    if (!utf8 || !luma_label_canonical(utf8, canonical, sizeof canonical)) return original;
    return [NSString stringWithUTF8String:canonical] ?: original;
}

// ---- trained scene model (optional)

static VNCoreMLModel *gSceneModel;
static IMP gPerform;
static const void *kModelResultsKey = &kModelResultsKey;
static const double kModelConfident = 0.6;

static VNCoreMLModel *SceneModel(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSURL *url = [[NSBundle mainBundle] URLForResource:@"LumaScene" withExtension:@"mlmodelc"];
        if (!url) return;
        MLModelConfiguration *config = [[[MLModelConfiguration alloc] init] autorelease];
        NSError *error = nil;
        MLModel *ml = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        VNCoreMLModel *vn = ml ? [VNCoreMLModel modelForMLModel:ml error:&error] : nil;
        if (vn) gSceneModel = [vn retain];
        else os_log_error(gLog, "LumaFix: LumaScene failed to load: %{public}@", error);
    });
    return gSceneModel;
}

/// SceneKind raw value -> the 0.12 keyword group it belongs to.
static LumaCategory ModelGroup(NSString *scene) {
    static NSDictionary<NSString *, NSNumber *> *map;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        map = [@{
            @"coast" : @(LUMA_CAT_SCENERY), @"mountain" : @(LUMA_CAT_SCENERY),
            @"lakeReflection" : @(LUMA_CAT_SCENERY), @"forest" : @(LUMA_CAT_SCENERY),
            @"snow" : @(LUMA_CAT_SCENERY), @"sky" : @(LUMA_CAT_SCENERY), @"flower" : @(LUMA_CAT_SCENERY),
            @"sunset" : @(LUMA_CAT_SCENERY), @"food" : @(LUMA_CAT_FOOD),
            @"architecture" : @(LUMA_CAT_CITY), @"street" : @(LUMA_CAT_CITY), @"nightCity" : @(LUMA_CAT_CITY),
        } retain];
    });
    return (LumaCategory)[map[scene] intValue];  // portrait, group, pet, indoor, document, general -> none
}

/// Runs LumaScene in the same Vision pass as the app's classification and
/// keeps its observations on the classification request.
static BOOL Luma_perform(id self, SEL _cmd, NSArray *requests, NSError **error) {
    typedef BOOL (*Fn)(id, SEL, NSArray *, NSError **);
    VNClassifyImageRequest *classify = nil;
    if (FROM_APP && SceneModel()) {
        for (id r in requests)
            if ([r isKindOfClass:[VNClassifyImageRequest class]]) classify = r;
    }
    if (!classify) return ((Fn)gPerform)(self, _cmd, requests, error);
    VNCoreMLRequest *model = [[[VNCoreMLRequest alloc] initWithModel:gSceneModel] autorelease];
    model.imageCropAndScaleOption = VNImageCropAndScaleOptionCenterCrop;
    BOOL ok = ((Fn)gPerform)(self, _cmd, [requests arrayByAddingObject:model], error);
    objc_setAssociatedObject(classify, kModelResultsKey, model.results, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return ok;
}

/// Returns the group the model is confident about, or -1.
static int ModelDecision(id classifyRequest) {
    NSArray *obs = objc_getAssociatedObject(classifyRequest, kModelResultsKey);
    if (obs.count == 0) return -1;
    double group[4] = {0, 0, 0, 0};
    for (VNClassificationObservation *o in obs) {
        if (![o isKindOfClass:[VNClassificationObservation class]]) return -1;
        group[ModelGroup(OriginalIdentifier(o))] += o.confidence;
    }
    int best = 0;
    for (int c = 1; c <= 3; c++)
        if (group[c] > group[best]) best = c;
    return group[best] >= kModelConfident ? best : -1;
}

static NSArray *Luma_results(id self, SEL _cmd) {
    NSArray *results = ((NSArray * (*)(id, SEL)) gResults)(self, _cmd);
    if (results.count == 0 || !FROM_APP) return results;

    NSUInteger count = results.count;
    LumaCategory *cats = calloc(count, sizeof *cats);
    if (!cats) return results;
    double score[4] = {0, 0, 0, 0};
    Class classification = [VNClassificationObservation class];
    for (NSUInteger i = 0; i < count; i++) {
        id obs = results[i];
        if (![obs isKindOfClass:classification]) {
            free(cats);
            return results;
        }
        const char *ident = OriginalIdentifier(obs).UTF8String;
        cats[i] = ident ? luma_label_category(ident) : LUMA_CAT_NONE;
        float confidence = [(VNClassificationObservation *)obs confidence];
        // Same window 0.12 looks at after the binary patch (top 8, > 0.25).
        if (i < 8 && confidence > 0.25f && cats[i] != LUMA_CAT_NONE)
            score[cats[i]] += confidence * luma_label_weight(ident);
    }
    int best = 0;  // score[0] stays 0, so any keyword group with evidence wins over "none"
    for (int c = LUMA_CAT_SCENERY; c <= LUMA_CAT_CITY; c++)
        if (score[c] > score[best]) best = c;
    int model = ModelDecision(self);
    if (model >= 0) best = model;  // confident model: 0 = keep no keyword group at all
    else if (best == 0) {
        free(cats);
        return results;
    }
    NSMutableArray *kept = [NSMutableArray arrayWithCapacity:count];
    for (NSUInteger i = 0; i < count; i++)
        if (cats[i] == LUMA_CAT_NONE || (best != 0 && (int)cats[i] == best)) [kept addObject:results[i]];
    free(cats);
    return kept;
}

#pragma mark - 2. Capture: HEVC instead of JPEG

static IMP gSettingsInit;
static IMP gRawSettings;
static _Thread_local int gBuildingSettings;

static NSDictionary *HEVCFormat(void) {
    return @{AVVideoCodecKey : AVVideoCodecTypeHEVC};
}

static id Luma_settingsInit(id self, SEL _cmd) {
    if (gBuildingSettings || object_getClass(self) != [AVCapturePhotoSettings class] || !FROM_APP)
        return ((id(*)(id, SEL))gSettingsInit)(self, _cmd);
    gBuildingSettings = 1;
    AVCapturePhotoSettings *hevc = [[AVCapturePhotoSettings photoSettingsWithFormat:HEVCFormat()] retain];
    gBuildingSettings = 0;
    if (!hevc) return ((id(*)(id, SEL))gSettingsInit)(self, _cmd);
    [self release];  // init consumes the allocated receiver
    return hevc;
}

static id Luma_rawSettings(id self, SEL _cmd, OSType raw, NSDictionary *processed) {
    if (FROM_APP && [processed[AVVideoCodecKey] isEqual:AVVideoCodecTypeJPEG]) {
        NSMutableDictionary *format = [[processed mutableCopy] autorelease];
        format[AVVideoCodecKey] = AVVideoCodecTypeHEVC;
        processed = format;
    }
    gBuildingSettings++;
    id result = ((id(*)(id, SEL, OSType, NSDictionary *))gRawSettings)(self, _cmd, raw, processed);
    gBuildingSettings--;
    return result;
}

#pragma mark - 3. Processing: no sRGB clipping

static IMP gContextInit;

static id Luma_contextInit(id self, SEL _cmd, NSDictionary *options) {
    id working = options[kCIContextWorkingColorSpace];
    if (FROM_APP && working && CFGetTypeID((CFTypeRef)working) == CGColorSpaceGetTypeID() &&
        IsSRGB((CGColorSpaceRef)working)) {
        NSMutableDictionary *patched = [[options mutableCopy] autorelease];
        CGColorSpaceRef extended = CGColorSpaceCreateWithName(kCGColorSpaceExtendedSRGB);
        if (extended) {
            patched[kCIContextWorkingColorSpace] = (id)extended;
            CGColorSpaceRelease(extended);
            if (!patched[kCIContextWorkingFormat]) patched[kCIContextWorkingFormat] = @(kCIFormatRGBAh);
            options = patched;
        }
    }
    return ((id(*)(id, SEL, NSDictionary *))gContextInit)(self, _cmd, options);
}

#pragma mark - 4. Output: 16-bit Display P3 export

static IMP gCreateCGImage;
static const double kExportMinPixels = 4.0e6;  // the viewfinder never renders this large

static CGImageRef Luma_createCGImage(id self, SEL _cmd, CIImage *image, CGRect rect, CIFormat format,
                                     CGColorSpaceRef space) {
    typedef CGImageRef (*Fn)(id, SEL, CIImage *, CGRect, CIFormat, CGColorSpaceRef);
    if (FROM_APP && format == kCIFormatRGBA8 && rect.size.width * rect.size.height >= kExportMinPixels &&
        IsSRGB(space)) {
        CGColorSpaceRef p3 = CGColorSpaceCreateWithName(kCGColorSpaceDisplayP3);
        CGImageRef wide = p3 ? ((Fn)gCreateCGImage)(self, _cmd, image, rect, kCIFormatRGBA16, p3) : NULL;
        if (p3) CGColorSpaceRelease(p3);
        if (wide) return wide;
    }
    return ((Fn)gCreateCGImage)(self, _cmd, image, rect, format, space);
}

#pragma mark - Install

__attribute__((constructor)) static void LumaFixInstall(void) {
    @autoreleasepool {
        gLog = os_log_create("com.example.LumaFix", "fix");
        gAppHeader = _dyld_get_image_header(0);

        gIdentifier = Hook([VNClassificationObservation class], @selector(identifier), (IMP)Luma_identifier);
        gResults = Hook([VNClassifyImageRequest class], @selector(results), (IMP)Luma_results);
        gPerform = Hook([VNImageRequestHandler class], @selector(performRequests:error:), (IMP)Luma_perform);

        gSettingsInit = Hook([AVCapturePhotoSettings class], @selector(init), (IMP)Luma_settingsInit);
        gRawSettings = Hook(object_getClass([AVCapturePhotoSettings class]),
                            @selector(photoSettingsWithRawPixelFormatType:processedFormat:),
                            (IMP)Luma_rawSettings);

        gContextInit = Hook([CIContext class], @selector(initWithOptions:), (IMP)Luma_contextInit);
        gCreateCGImage = Hook([CIContext class], @selector(createCGImage:fromRect:format:colorSpace:),
                              (IMP)Luma_createCGImage);

        BOOL modelBundled = [[NSBundle mainBundle] URLForResource:@"LumaScene" withExtension:@"mlmodelc"] != nil;
        if (modelBundled) {  // load off the main thread now, so the first frame does not wait
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                if (SceneModel()) os_log(gLog, "LumaFix: LumaScene loaded");
            });
        }
        os_log(gLog, "LumaFix active: labels=%d sceneModel=%d capture=%d context=%d export=%d",
               gIdentifier && gResults, modelBundled && gPerform != NULL, gSettingsInit && gRawSettings,
               gContextInit != NULL, gCreateCGImage != NULL);
    }
}
