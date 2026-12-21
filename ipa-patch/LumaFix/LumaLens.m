// LumaLens — which camera the AI framing uses (MRC, -fno-objc-arc).
//
// 0.12's AI framing (Capture.direct in the binary) asks Framer.zoom for a
// zoom inside [mult x minAvailableVideoZoomFactor, min(lenses, mult x max)].
// Framer only ever widens when the ideal view does not fit and never zooms
// back in while the subject box touches the frame edges, and 1.0 (display
// 0.5x) is both the floor and a snap target; so in practice it slid to the
// ultra-wide and stayed there, and rarely reached the telephoto.
//
// Here the lower bound is replaced for that one call site only (checked by
// return address and by the instructions there; any other build of the app
// leaves the hook inert):
//   floor  the main camera, unless LumaVision's framing head has asked for a
//          wider view for about a second (then the ultra-wide), or for one at
//          the telephoto's zoom for about a second (then the telephoto);
//   hold   when the head finds the frame good and its zoom right, the floor
//          rises to just below the current zoom (inside the app's deadband),
//          so the framing stops pulling back and forth; zooming in stays with
//          the app, whose subject-box rule keeps the subject in frame.
// Pinch, lens buttons and the app's own gating (3 steady frames, 1.6 s
// between moves, motion) are untouched. See luma_lens_band in LumaPolicy.c.

#import <AVFoundation/AVFoundation.h>
#import <mach-o/loader.h>
#import <objc/runtime.h>
#import <os/lock.h>

#include <math.h>

#import "LumaFixCommon.h"
#import "LumaLens.h"
#include "LumaPolicy.h"

#if __has_feature(objc_arc)
#error "LumaLens.m must be compiled with -fno-objc-arc"
#endif

// Capture.direct(plan:device:now:) in Luma 0.12 (11): the instruction after the call
// `lower = mult * device.minAvailableVideoZoomFactor`.
static const uint64_t kMinSite = 0x10004c588;  // fmul d10, d9, d0
static const uint32_t kMinWord = 0x1e60092a;
static const uint64_t kTextBase = 0x100000000;

static const void *gMinSite;
static os_unfair_lock gLensLock = OS_UNFAIR_LOCK_INIT;
static luma_lens gLens;
static AVCaptureDevice *gDevice;  // the camera the AI framing last drove (retained)

enum { kMaxClasses = 4 };
static Class gClasses[kMaxClasses];
static IMP gMinIMP[kMaxClasses];
static int gClassCount;  // published after its slot is filled
static IMP gInputInit;

static double Now(void) { return CFAbsoluteTimeGetCurrent(); }

static IMP OriginalMin(Class cls) {
    int n = __atomic_load_n(&gClassCount, __ATOMIC_ACQUIRE);
    for (; cls; cls = class_getSuperclass(cls))
        for (int i = 0; i < n; i++)
            if (gClasses[i] == cls) return gMinIMP[i];
    return NULL;
}

/// Display zoom of each lens, ascending (1 entry on a single camera).
static int Lenses(AVCaptureDevice *d, double mult, double *out, int cap) {
    int n = 0;
    out[n++] = mult;  // videoZoomFactor 1 = the widest constituent
    if ([d isVirtualDevice])
        for (NSNumber *f in d.virtualDeviceSwitchOverVideoZoomFactors)
            if (n < cap && f.doubleValue > 1.0) out[n++] = mult * f.doubleValue;
    return n;
}

/// The floor for this decision, in display units.
static double Floor(AVCaptureDevice *d, double mult) {
    double lenses[8], lo, hi;
    int n = Lenses(d, mult, lenses, 8);
    double now = Now(), current = d.videoZoomFactor * mult;
    os_unfair_lock_lock(&gLensLock);
    if (gDevice != d) {  // another camera: start over
        [gDevice release];
        gDevice = [d retain];
        luma_lens_reset(&gLens);
    }
    luma_lens_band(&gLens, lenses, n, current, now, &lo, &hi);
    os_unfair_lock_unlock(&gLensLock);
    return lo;
}

static CGFloat Luma_minZoom(AVCaptureDevice *self, SEL _cmd) {
    const void *ra = __builtin_return_address(0);
    IMP original = OriginalMin(object_getClass(self));
    if (!original) return 1.0;  // cannot happen: the slot is filled before the hook goes in
    CGFloat v = ((CGFloat(*)(id, SEL))original)(self, _cmd);
    if (ra != gMinSite || self.position == AVCaptureDevicePositionFront) return v;
    double mult = self.displayVideoZoomFactorMultiplier;
    if (!(mult > 0) || !isfinite(mult)) return v;
    CGFloat lowest = Floor(self, mult) / mult;
    CGFloat maxv = self.maxAvailableVideoZoomFactor;
    if (lowest > maxv) lowest = maxv;
    return lowest > v ? lowest : v;
}

/// Hooks the concrete class of a camera the app opens (devices are private
/// subclasses that implement the zoom getters themselves).
static void HookDeviceClass(Class cls) {
    if (!cls || !gMinSite) return;
    @synchronized([AVCaptureDevice class]) {
        int n = gClassCount;
        for (int i = 0; i < n; i++)
            if (gClasses[i] == cls) return;
        if (n == kMaxClasses) return;
        SEL sel = @selector(minAvailableVideoZoomFactor);
        Method m = class_getInstanceMethod(cls, sel);
        if (!m) return;
        gClasses[n] = cls;
        gMinIMP[n] = method_getImplementation(m);  // what LumaHook would return (own or inherited)
        __atomic_store_n(&gClassCount, n + 1, __ATOMIC_RELEASE);
        LumaHook(cls, sel, (IMP)Luma_minZoom);
        os_log(gLumaLog, "LumaLens: lens policy on %{public}s", class_getName(cls));
    }
}

static AVCaptureDevice *gInputDevice;  // the camera the app opened last (retained)

static id Luma_inputInit(id self, SEL _cmd, AVCaptureDevice *device, NSError **error) {
    if ([device isKindOfClass:[AVCaptureDevice class]] && [device hasMediaType:AVMediaTypeVideo]) {
        HookDeviceClass(object_getClass(device));
        os_unfair_lock_lock(&gLensLock);
        if (gInputDevice != device) {
            [gInputDevice release];
            gInputDevice = [device retain];
        }
        os_unfair_lock_unlock(&gLensLock);
    }
    return ((id(*)(id, SEL, AVCaptureDevice *, NSError **))gInputInit)(self, _cmd, device, error);
}

static const void *Site(const struct mach_header *app, uint64_t vmaddr, uint32_t word) {
    const uint32_t *p = (const uint32_t *)((const char *)app + (vmaddr - kTextBase));
    if (p[0] != word || (p[-1] & 0xfc000000u) != 0x94000000u) return NULL;  // not "bl; fmul"
    return p;
}

void LLInstall(void) {
    const struct mach_header *app = LumaAppHeader();
    if (!app || app->magic != MH_MAGIC_64) return;
    luma_lens_reset(&gLens);
    gMinSite = Site(app, kMinSite, kMinWord);
    if (!gMinSite) {
        os_log(gLumaLog, "LumaLens: AI zoom call site not found (another build?): lens policy off");
        return;
    }
    gInputInit = LumaHook([AVCaptureDeviceInput class], @selector(initWithDevice:error:), (IMP)Luma_inputInit);
    os_log(gLumaLog, "LumaLens: armed (%d)", gInputInit != NULL);
}

AVCaptureDevice *LLCopyDevice(void) {
    os_unfair_lock_lock(&gLensLock);
    AVCaptureDevice *d = [gInputDevice retain];
    os_unfair_lock_unlock(&gLensLock);
    return d;
}

BOOL LLArmed(void) { return gMinSite != NULL && gInputInit != NULL; }

void LLObserve(const float framing[4]) {
    if (!gMinSite || !isfinite(framing[0])) return;
    os_unfair_lock_lock(&gLensLock);
    AVCaptureDevice *d = [gDevice retain];
    os_unfair_lock_unlock(&gLensLock);
    if (!d) return;  // the AI framing has not run yet
    if (![d isRampingVideoZoom]) {
        double zoom = d.videoZoomFactor * d.displayVideoZoomFactorMultiplier;
        os_unfair_lock_lock(&gLensLock);
        if (gDevice == d) luma_lens_update(&gLens, framing, zoom, Now());
        os_unfair_lock_unlock(&gLensLock);
    }
    [d release];
}

void LLReset(void) {
    os_unfair_lock_lock(&gLensLock);
    luma_lens_reset(&gLens);
    os_unfair_lock_unlock(&gLensLock);
}

void LLStats(unsigned *holds, unsigned *switches, int *base) {
    os_unfair_lock_lock(&gLensLock);
    *holds = gLens.holds;
    *switches = gLens.switches;
    *base = gLens.base;
    os_unfair_lock_unlock(&gLensLock);
}
