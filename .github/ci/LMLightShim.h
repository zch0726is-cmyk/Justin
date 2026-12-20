// CI-only stand-in for the app's C photometry struct, so LumaApple can be
// type-checked outside the original Xcode project. Only the fields that
// Photometry(light:) reads; the real LMLight (43 fields) comes from the app.
#include <stdint.h>
typedef struct {
    float mean, sky, horizonConfidence, golden, snow, foliage, mirror, haze, clipped;
    uint8_t backlit, dark;
} LMLight;
