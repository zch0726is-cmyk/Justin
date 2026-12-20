import Foundation

/// Looks offered by Luma (names from 0.12: 原色 / 琥珀 400 / 晴海 100 / 夜幕 800 / 银盐 320).
public enum StyleKind: String, CaseIterable, Codable, Sendable {
    case original, amber, tide, neon, mono

    public var displayName: String {
        switch self {
        case .original: return "原色"
        case .amber: return "琥珀 400"
        case .tide: return "晴海 100"
        case .neon: return "夜幕 800"
        case .mono: return "银盐 320"
        }
    }

    /// Automatic look for a committed scene.
    public static func automatic(for scene: SceneKind, photometry p: Photometry) -> StyleKind {
        switch scene {
        case .nightCity: return .neon
        case .sunset, .food: return .amber
        case .coast, .lakeReflection, .sky, .snow: return .tide
        case .portrait, .group: return p.golden > 0.5 ? .amber : .original
        default: return .original
        }
    }
}

/// User adjustments (Luma's `ColourTune`): mix 0...1 strength, warmth/tint −1...1.
public struct ColourTune: Equatable, Codable, Sendable {
    public var mix: Double = 1
    public var warmth: Double = 0
    public var tint: Double = 0
    public init(mix: Double = 1, warmth: Double = 0, tint: Double = 0) {
        self.mix = mix; self.warmth = warmth; self.tint = tint
    }
}

/// Parametric description of a look. One recipe drives both the live viewfinder
/// preview and the final render, so what you see is what is saved.
public struct StyleRecipe: Equatable, Codable, Sendable {
    public var exposure: Double = 0        // stops, applied before the curve
    public var contrast: Double = 0        // −1...1 (S-curve strength)
    public var blackLift: Double = 0       // 0...0.1 (faded blacks)
    public var saturation: Double = 1
    public var vibrance: Double = 0        // boosts low-saturation colours more
    public var warmth: Double = 0          // −1...1
    public var tint: Double = 0            // −1...1 (green ↔ magenta)
    public var shadowTint: [Double] = [0, 0, 0]     // added to shadows (RGB)
    public var highlightTint: [Double] = [0, 0, 0]  // added to highlights (RGB)
    public var monochrome: Bool = false

    public init() {}

    public static func preset(_ kind: StyleKind) -> StyleRecipe {
        var r = StyleRecipe()
        switch kind {
        case .original:
            r.contrast = 0.05; r.vibrance = 0.08
        case .amber:
            r.contrast = 0.12; r.warmth = 0.28; r.saturation = 1.02; r.vibrance = 0.1
            r.blackLift = 0.025; r.shadowTint = [0.01, -0.004, -0.02]; r.highlightTint = [0.03, 0.012, -0.02]
        case .tide:
            r.contrast = 0.1; r.warmth = -0.12; r.saturation = 1.04; r.vibrance = 0.18
            r.shadowTint = [-0.015, 0.004, 0.02]; r.highlightTint = [0, 0.006, 0.012]
        case .neon:
            r.contrast = 0.2; r.warmth = -0.18; r.tint = 0.08; r.saturation = 1.12; r.vibrance = 0.12
            r.blackLift = 0.015; r.shadowTint = [-0.01, 0, 0.03]; r.highlightTint = [0.02, -0.01, 0.01]
        case .mono:
            r.monochrome = true; r.contrast = 0.22; r.blackLift = 0.02; r.saturation = 0
        }
        return r
    }

    /// Recipe with the user's tune applied (mix blends towards neutral).
    public func tuned(_ t: ColourTune) -> StyleRecipe {
        var r = self
        let m = clamp(t.mix, 0, 1)
        r.contrast *= m; r.blackLift *= m; r.vibrance *= m
        r.saturation = 1 + (saturation - 1) * m
        r.warmth = warmth * m + t.warmth * 0.5
        r.tint = tint * m + t.tint * 0.5
        r.shadowTint = shadowTint.map { $0 * m }
        r.highlightTint = highlightTint.map { $0 * m }
        return r
    }

    /// Apply to one display-referred RGB triple in 0...1 (gamma-encoded P3).
    public func apply(_ rgb: (Double, Double, Double)) -> (Double, Double, Double) {
        var (r, g, b) = rgb
        // exposure in linear light
        if exposure != 0 {
            let k = pow(2, exposure)
            r = srgbEncode(srgbDecode(r) * k); g = srgbEncode(srgbDecode(g) * k); b = srgbEncode(srgbDecode(b) * k)
        }
        // white balance shift (simple, perceptual)
        r += warmth * 0.06 + tint * 0.03
        g -= tint * 0.05
        b -= warmth * 0.06 - tint * 0.03
        // luminance
        var y = 0.2627 * r + 0.6780 * g + 0.0593 * b   // BT.2020 weights work well for P3 too
        if monochrome { r = y; g = y; b = y }
        // saturation + vibrance
        let maxc = max(r, g, b), minc = min(r, g, b)
        let sat = maxc > 0 ? (maxc - minc) / maxc : 0
        let s = saturation * (1 + vibrance * (1 - sat))
        r = y + (r - y) * s; g = y + (g - y) * s; b = y + (b - y) * s
        // tone curve: S-curve around 0.5 plus black lift
        func curve(_ v: Double) -> Double {
            let x = clamp(v, 0, 1)
            let sCurve = x + contrast * (x - 0.5) * (1 - abs(2 * x - 1)) * 1.0
            return blackLift + (1 - blackLift) * clamp(sCurve, 0, 1)
        }
        r = curve(r); g = curve(g); b = curve(b)
        // split toning weighted by luminance
        y = 0.2627 * r + 0.6780 * g + 0.0593 * b
        let shadowW = 1 - smoothstep(0.0, 0.5, y), highW = smoothstep(0.5, 1.0, y)
        r += shadowTint[0] * shadowW + highlightTint[0] * highW
        g += shadowTint[1] * shadowW + highlightTint[1] * highW
        b += shadowTint[2] * shadowW + highlightTint[2] * highW
        return (clamp(r, 0, 1), clamp(g, 0, 1), clamp(b, 0, 1))
    }

    /// RGBA float32 3D LUT for `CIColorCubeWithColorSpace` (red fastest, then green, then blue).
    public func cube(dimension n: Int = 33) -> [Float] {
        var out = [Float](); out.reserveCapacity(n * n * n * 4)
        let d = Double(n - 1)
        for bi in 0..<n {
            for gi in 0..<n {
                for ri in 0..<n {
                    let (r, g, b) = apply((Double(ri) / d, Double(gi) / d, Double(bi) / d))
                    out.append(Float(r)); out.append(Float(g)); out.append(Float(b)); out.append(1)
                }
            }
        }
        return out
    }

    /// The same cube as raw bytes (what CoreImage's `inputCubeData` wants).
    public func cubeData(dimension n: Int = 33) -> Data {
        let floats = cube(dimension: n)
        return floats.withUnsafeBufferPointer { Data(buffer: $0) }
    }
}

// sRGB / Display P3 transfer function (both use the sRGB curve).
@inline(__always) func srgbDecode(_ v: Double) -> Double {
    v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
}
@inline(__always) func srgbEncode(_ v: Double) -> Double {
    v <= 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055
}
