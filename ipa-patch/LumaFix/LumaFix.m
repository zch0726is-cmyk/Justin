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
//      If the app bundle contains LumaVision.mlmodelc (training/hf), its scene
//      head decides the group when it is confident; e.g. an indoor frame keeps
//      no scenery keywords at all. The other models (aesthetic, composition,
//      lighting, portrait, depth) and their scheduling are in LumaModels.m.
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
#import "LumaFixCommon.h"
#import "LumaModels.h"

#if __has_feature(objc_arc)
#error "LumaFix.m must be compiled with -fno-objc-arc"
#endif

os_log_t gLumaLog;
#define gLog gLumaLog
static const struct mach_header *gAppHeader;

/// True when the hooked method was called from the main executable, so
/// Apple's own internal calls are left alone. `objc_msgSend` tail-calls the
/// IMP, so the return address is the app's call site.
BOOL LumaCalledFromApp(const void *returnAddress) {
    Dl_info info;
    if (!gAppHeader || !dladdr(returnAddress, &info)) return NO;
    return info.dli_fbase == (void *)gAppHeader;
}

/// Replaces `sel` on exactly `cls` (adding an override when the method is
/// inherited) and returns the implementation to call through to.
IMP LumaHook(Class cls, SEL sel, IMP replacement) {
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

// ---- trained scene model (LumaVision scene head, see LumaModels.m)

static IMP gPerform;
static const double kModelConfident = 0.6;

/// luma_train.taxonomy.SCENE_CLASSES index -> the 0.12 keyword group.
static const LumaCategory kSceneGroup[18] = {
    LUMA_CAT_NONE,    LUMA_CAT_NONE,    LUMA_CAT_FOOD,    LUMA_CAT_CITY,    LUMA_CAT_CITY,    LUMA_CAT_CITY,
    LUMA_CAT_SCENERY, LUMA_CAT_SCENERY, LUMA_CAT_SCENERY, LUMA_CAT_SCENERY, LUMA_CAT_SCENERY, LUMA_CAT_SCENERY,
    LUMA_CAT_SCENERY, LUMA_CAT_SCENERY, LUMA_CAT_NONE,    LUMA_CAT_NONE,    LUMA_CAT_NONE,    LUMA_CAT_NONE,
};  // portrait group food architecture street nightCity mountain coast lakeReflection forest snow sunset
    // sky flower pet indoor document general

/// One Vision pass for the app's requests plus whatever model work is due.
static BOOL Luma_perform(id self, SEL _cmd, NSArray *requests, NSError **error) {
    typedef BOOL (*Fn)(id, SEL, NSArray *, NSError **);
    if (!FROM_APP || !LMVisionBundled()) return ((Fn)gPerform)(self, _cmd, requests, error);
    return LMPerform(self, requests, error, ^BOOL(NSArray *r, NSError **e) {
        return ((Fn)gPerform)(self, _cmd, r, e);
    });
}

/// Returns the group the model is confident about, or -1.
static int ModelDecision(id classifyRequest) {
    const float *p = LMSceneProbabilities(classifyRequest);
    if (!p) return -1;
    double group[4] = {0, 0, 0, 0};
    for (int i = 0; i < 18; i++) group[kSceneGroup[i]] += p[i];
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

        gIdentifier = LumaHook([VNClassificationObservation class], @selector(identifier), (IMP)Luma_identifier);
        gResults = LumaHook([VNClassifyImageRequest class], @selector(results), (IMP)Luma_results);
        gPerform = LumaHook([VNImageRequestHandler class], @selector(performRequests:error:), (IMP)Luma_perform);

        gSettingsInit = LumaHook([AVCapturePhotoSettings class], @selector(init), (IMP)Luma_settingsInit);
        gRawSettings = LumaHook(object_getClass([AVCapturePhotoSettings class]),
                            @selector(photoSettingsWithRawPixelFormatType:processedFormat:),
                            (IMP)Luma_rawSettings);

        gContextInit = LumaHook([CIContext class], @selector(initWithOptions:), (IMP)Luma_contextInit);
        gCreateCGImage = LumaHook([CIContext class], @selector(createCGImage:fromRect:format:colorSpace:),
                              (IMP)Luma_createCGImage);

        LMInstall();
        os_log(gLog, "LumaFix active: labels=%d sceneModel=%d capture=%d context=%d export=%d",
               gIdentifier && gResults, LMVisionBundled() && gPerform != NULL, gSettingsInit && gRawSettings,
               gContextInit != NULL, gCreateCGImage != NULL);
    }
}
