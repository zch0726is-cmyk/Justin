// LumaLens: the lens policy of the AI framing (see LumaLens.m).
#pragma once

#import <Foundation/Foundation.h>

/// Finds the AI zoom call site in the app and hooks the cameras it opens.
void LLInstall(void);
/// Whether the call site was found (this build of the app) and the hooks are in.
BOOL LLArmed(void);
/// One viewfinder pass of LumaVision's framing head (LumaVisionOut.framing).
void LLObserve(const float framing[4]);
/// Forget the smoothed opinion (background, camera change).
void LLReset(void);
@class AVCaptureDevice;
/// The camera the app opened last (retained: release it), nil before the app opens one.
AVCaptureDevice *LLCopyDevice(void) NS_RETURNS_RETAINED;
/// For the stats line.
void LLStats(unsigned *holds, unsigned *switches, int *base);
