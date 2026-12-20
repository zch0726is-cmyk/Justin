// LumaModels: the on-device models and their scheduling (see LumaModels.m).
#pragma once

#import <Foundation/Foundation.h>

/// Installs the model hooks. `performOriginal` receives the original
/// -[VNImageRequestHandler performRequests:error:] so the scene hook in
/// LumaFix.m and the model passes share one swizzle.
void LMInstall(void);

/// Called by the performRequests hook in LumaFix.m for calls from the app.
/// Adds the LumaVision request when one is due, runs `perform`, then hands the
/// outputs to the scene decision, the aesthetic fusion and the face pass.
BOOL LMPerform(id handler, NSArray *requests, NSError **error,
               BOOL (^perform)(NSArray *requests, NSError **error));

/// Scene probabilities for a VNClassifyImageRequest of the current pass, or
/// the cached ones of a recent frame; NULL if none. 18 floats, in
/// luma_train.taxonomy.SCENE_CLASSES order.
const float *LMSceneProbabilities(id classifyRequest);

/// For the log line: which models are bundled.
BOOL LMVisionBundled(void);
BOOL LMDepthBundled(void);
