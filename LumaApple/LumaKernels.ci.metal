// Core Image Metal kernels. Build with the Core Image rule:
//   Other Metal Compiler Flags: -fcikernel
//   Other Metal Linker Flags (MTLLINKER_FLAGS): -cikernel
// and ship the result as LumaKernels.ci.metallib (see docs/luma-0.13-integration.md).
#include <CoreImage/CoreImage.h>

extern "C" {
namespace coreimage {

/// Transfers the original photo's HDR boost onto the styled SDR image.
/// hdr / sdr / styled are the same pixel of: the gain-map-expanded original,
/// the SDR original, and the styled SDR result (linear, premultiplied, alpha 1).
float4 lumaHDRStyle(sample_t hdr, sample_t sdr, sample_t styled, float headroom) {
    float3 ratio = hdr.rgb / max(sdr.rgb, float3(1e-4));
    ratio = clamp(ratio, float3(1.0), float3(max(headroom, 1.0)));
    return float4(styled.rgb * ratio, styled.a);
}

}
}
