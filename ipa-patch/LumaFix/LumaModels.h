// LumaModels: the on-device models and their scheduling (see LumaModels.m).
#pragma once

#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>

/// Installs the model hooks and starts loading LumaVision.
void LMInstall(void);

/// Called by the performRequests hook in LumaFix.m for calls from the app.
/// Starts the viewfinder pass (asynchronously, on the frame the handler was
/// made from) when one is due, runs `perform`, then gives still passes the
/// fused aesthetic score and the eye-weighted face quality.
BOOL LMPerform(id handler, NSArray *requests, NSError **error,
               BOOL (^perform)(NSArray *requests, NSError **error));

/// The keyword group (0 none, 1 scenery, 2 food, 3 city) the scene model is
/// confident about after smoothing over recent frames, or -1 when it has no
/// recent, confident opinion (the app's own labels then decide).
int LMSceneDecision(void);

/// The app's latest viewfinder frame (+1, CGImageRelease it), NULL before the first one.
CGImageRef LMCopyLatestFrame(void);

/// One LumaVision pass on an image of our own (tap-to-compose scores candidate crops this way).
/// NO when the model is not loaded (yet).
struct LumaVisionOut;
BOOL LMRunVisionOnImage(CGImageRef image, struct LumaVisionOut *out);

/// For the log line: which models are bundled.
BOOL LMVisionBundled(void);
BOOL LMDepthBundled(void);
