import Foundation

/// Per-image signals for the aesthetic decision.
public struct AestheticSignals: Equatable, Sendable {
    /// Trained aesthetic model (training/aesthetic): mean score normalized to 0...1.
    public var model: Double?
    /// Trained model's preference logit (Bradley–Terry head), comparable between images.
    public var preference: Double?
    /// Apple `VNCalculateImageAestheticsScoresRequest.overallScore` (−1...1).
    public var apple: Double?
    public var isUtility: Bool = false      // screenshots, documents, receipts
    public var sharpness: Double?           // 0...1
    public var eyesOpen: Double?            // 0...1, min over faces
    public var clippedHighlights: Double = 0
    public var crushedShadows: Double = 0
    public init() {}
}

public struct AestheticScore: Equatable, Sendable {
    public var total: Double
    public var aesthetic: Double
    public var technical: Double
    public var composition: Double
}

public struct AestheticFusion: Sendable {
    public var weightModel = 0.55
    public var weightApple = 0.15
    public var weightComposition = 0.2
    public var weightTechnical = 0.1
    public init() {}

    public func score(_ s: AestheticSignals, spatial: SpatialContext, scene: SceneKind) -> AestheticScore {
        let apple01 = s.apple.map { ($0 + 1) / 2 }
        var aWeights = 0.0, aSum = 0.0
        if let m = s.model { aSum += weightModel * m; aWeights += weightModel }
        if let a = apple01 { aSum += weightApple * a; aWeights += weightApple }
        let aesthetic = aWeights > 0 ? aSum / aWeights : 0.5

        let comp = compositionScore(spatial, scene: scene)
        var tech = 1.0
        if let sh = s.sharpness { tech *= 0.4 + 0.6 * sh }
        if let e = s.eyesOpen { tech *= 0.3 + 0.7 * smoothstep(0.15, 0.5, e) }
        tech *= 1 - 0.6 * clamp(s.clippedHighlights * 4, 0, 1)
        tech *= 1 - 0.3 * clamp(s.crushedShadows * 3, 0, 1)

        let total = (aesthetic * (weightModel + weightApple) + comp * weightComposition + tech * weightTechnical)
            / (weightModel + weightApple + weightComposition + weightTechnical)
        return AestheticScore(total: s.isUtility ? total * 0.5 : total,
                              aesthetic: aesthetic, technical: tech, composition: comp)
    }

    func compositionScore(_ s: SpatialContext, scene: SceneKind) -> Double {
        var c = 1.0
        if s.subject != nil {
            let off = hypot(s.thirdsOffset.x, s.thirdsOffset.y)
            c *= 1 - 0.5 * smoothstep(0.04, 0.2, off)
        }
        c *= 1 - 0.4 * smoothstep(1.0, 4.0, abs(s.horizonTilt))
        c *= 1 - 0.3 * s.edgeClutter
        if scene.involvesPeople, let hr = s.headroom {
            if hr < 0.02 { c *= 0.75 }
            if hr > 0.35 { c *= 0.85 }
        }
        if scene.isLandscape && s.horizonOnThird { c = min(1, c * 1.1) }
        return clamp(c, 0, 1)
    }

    /// Pick the best frame of a burst. Preference logits (pairwise-trained)
    /// break near-ties between similar frames better than absolute scores.
    public func best(of frames: [(AestheticSignals, SpatialContext)], scene: SceneKind) -> Int? {
        guard !frames.isEmpty else { return nil }
        let scored = frames.enumerated().map { i, f -> (Int, Double) in
            var t = score(f.0, spatial: f.1, scene: scene).total
            if let p = f.0.preference { t += 0.05 * tanh(p) }
            return (i, t)
        }
        return scored.max { $0.1 < $1.1 }?.0
    }
}

/// Crop selection that protects resolution.
///
/// 0.12 always cropped to the AI framing after capture ("拍摄后裁到取景框"),
/// throwing away pixels even when the gain was marginal. Here a crop must earn
/// its resolution loss, and is never allowed below `minPixels`.
public struct CropSelector: Sendable {
    public var minAreaFraction = 0.6
    public var minPixels = 8_000_000.0          // ≈ 8 MP
    public var gainPerAreaLost = 0.25           // score gain needed per 100% area lost
    public init() {}

    public struct Candidate: Equatable, Sendable {
        public var rect: NRect
        public var score: Double
        public init(rect: NRect, score: Double) { self.rect = rect; self.score = score }
    }

    /// `candidates` must include the full frame (`NRect.unit`). Returns the chosen rect.
    public func choose(_ candidates: [Candidate], imagePixels: Double) -> NRect {
        guard let full = candidates.first(where: { $0.rect == .unit }) else {
            return candidates.max { $0.score < $1.score }?.rect ?? .unit
        }
        var best = full
        var bestValue = full.score
        for c in candidates where c.rect != .unit {
            let area = c.rect.clamped.area
            guard area >= minAreaFraction, area * imagePixels >= minPixels else { continue }
            let value = c.score - gainPerAreaLost * (1 - area)
            if value > bestValue + 0.01 { best = c; bestValue = value }
        }
        return best.rect
    }
}
