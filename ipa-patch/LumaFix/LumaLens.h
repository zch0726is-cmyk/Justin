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
/// For the stats line.
void LLStats(unsigned *holds, unsigned *switches, int *base);
