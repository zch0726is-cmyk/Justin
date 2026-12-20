import Foundation

/// One classification label from Vision (`VNClassificationObservation`).
public struct Label: Equatable, Sendable {
    public var identifier: String
    public var confidence: Double
    public init(_ identifier: String, _ confidence: Double) {
        self.identifier = identifier; self.confidence = confidence
    }
}

/// Photometric measurements (subset of Luma's `LMLight`), all 0...1 unless noted.
public struct Photometry: Equatable, Sendable {
    public var meanLuma: Double = 0.45
    public var skyFraction: Double = 0          // share of frame classified as sky
    public var horizonConfidence: Double = 0
    public var golden: Double = 0               // warm low-sun likelihood
    public var snow: Double = 0                 // bright low-saturation texture
    public var foliage: Double = 0              // green vegetation share
    public var mirror: Double = 0               // vertical symmetry (reflection)
    public var haze: Double = 0
    public var backlit: Bool = false
    public var isDark: Bool = false             // night / low light
    public var saturatedHighlights: Double = 0  // share of neon-like saturated bright pixels
    public init() {}
}

/// Who/what is in the frame. All areas are fractions of the frame.
public struct SubjectEvidence: Equatable, Sendable {
    public var faces: [NRect] = []
    public var bodies: [NRect] = []
    public var salient: NRect? = nil
    public var petBoxes: [NRect] = []
    public var textCoverage: Double = 0         // from VNRecognizeText / rectangles, 0...1
    public init() {}

    public var largestFaceArea: Double { faces.map(\.area).max() ?? 0 }
    public var largestBodyArea: Double { bodies.map(\.area).max() ?? 0 }
    /// People that are big enough to be the subject (not passers-by).
    public var prominentPeople: Int {
        let faceCount = faces.filter { $0.area >= 0.004 }.count
        let bodyCount = bodies.filter { $0.area >= 0.03 }.count
        return max(faceCount, bodyCount)
    }
}

public struct SceneEvidence: Sendable {
    /// Softmax output of the trained scene model, keyed by `SceneKind`. Nil when
    /// the model is unavailable (falls back to Vision + rules).
    public var model: [SceneKind: Double]?
    public var labels: [Label]
    public var photometry: Photometry
    public var subject: SubjectEvidence
    public init(model: [SceneKind: Double]? = nil, labels: [Label] = [],
                photometry: Photometry = Photometry(), subject: SubjectEvidence = SubjectEvidence()) {
        self.model = model; self.labels = labels; self.photometry = photometry; self.subject = subject
    }
}

public struct SceneDecision: Equatable, Sendable {
    public var probabilities: [SceneKind: Double]
    public var top: SceneKind
    public var confidence: Double
    /// Probability gap between first and second class.
    public var margin: Double
    /// True when people are big enough that the scene is "people in X" rather
    /// than "X with tiny people".
    public var peopleDominant: Bool

    public func probability(_ k: SceneKind) -> Double { probabilities[k] ?? 0 }
}

/// Joint evidence fusion: trained model + Vision labels + photometry + subject
/// geometry. Works in log space so each source can only shift, not veto.
public struct SceneFusion: Sendable {
    public struct Weights: Sendable {
        public var model: Double = 1.0
        public var labels: Double = 2.2
        public var rules: Double = 1.0
        /// Labels below this confidence are ignored (0.12 used 0.15 on top-12).
        public var minLabelConfidence: Double = 0.08
        public var maxLabels: Int = 20
        public init() {}
    }

    public var weights: Weights
    public var labelMap: VisionLabelMap

    public init(weights: Weights = Weights(), labelMap: VisionLabelMap = .standard) {
        self.weights = weights; self.labelMap = labelMap
    }

    public func decide(_ e: SceneEvidence) -> SceneDecision {
        var logit: [SceneKind: Double] = [:]
        for k in SceneKind.allCases { logit[k] = 0 }

        // 1. Trained model (dominant source when present).
        if let model = e.model {
            for k in SceneKind.allCases {
                logit[k, default: 0] += weights.model * log(max(model[k] ?? 0, 1e-4))
            }
        }

        // 2. Vision labels, confidence-weighted, whole-word matching.
        let labelScores = labelEvidence(e.labels)
        for (k, s) in labelScores { logit[k, default: 0] += weights.labels * s }

        // 3. Photometric and geometric rules.
        for (k, s) in ruleEvidence(e) { logit[k, default: 0] += weights.rules * s }

        // 4. People: who is the subject?
        let peopleDominant = isPeopleDominant(e.subject)
        if peopleDominant {
            let n = e.subject.prominentPeople
            logit[.portrait, default: 0] += n <= 1 ? 3.0 : 0.5
            logit[.group, default: 0] += n >= 2 ? 3.0 : -1.0
        } else {
            // Small people in a big scene: do not let "person" labels win.
            logit[.portrait, default: 0] -= 1.5
            logit[.group, default: 0] -= 1.5
        }

        // Without a model, `general` is the floor: it wins only if nothing has evidence.
        if e.model == nil { logit[.general, default: 0] += 0.6 }

        let probs = softmax(logit)
        let sorted = probs.sorted { $0.value > $1.value }
        let top = sorted[0]
        let second = sorted.count > 1 ? sorted[1].value : 0
        return SceneDecision(probabilities: probs, top: top.key, confidence: top.value,
                             margin: top.value - second, peopleDominant: peopleDominant)
    }

    /// Sum of confidence × weight per scene, squashed so many weak labels can't beat one strong one.
    func labelEvidence(_ labels: [Label]) -> [SceneKind: Double] {
        var raw: [SceneKind: Double] = [:]
        let usable = labels
            .filter { $0.confidence >= weights.minLabelConfidence }
            .sorted { $0.confidence > $1.confidence }
            .prefix(weights.maxLabels)
        for l in usable {
            for v in labelMap.votes(for: l.identifier) {
                raw[v.scene, default: 0] += l.confidence * v.weight
            }
        }
        // 1 - exp(-x): diminishing returns, 0...1
        return raw.mapValues { 1 - exp(-1.6 * $0) }
    }

    func ruleEvidence(_ e: SceneEvidence) -> [SceneKind: Double] {
        let p = e.photometry
        var r: [SceneKind: Double] = [:]
        // Some sky is normal for every landscape; only a sky-dominated frame is "sky".
        let skyish = smoothstep(0.15, 0.45, p.skyFraction)
        r[.sky] = 1.2 * smoothstep(0.5, 0.8, p.skyFraction) * (1 - p.golden)
        r[.sunset] = 1.6 * p.golden * smoothstep(0.05, 0.25, p.skyFraction)
        r[.snow] = 1.4 * p.snow
        r[.forest] = 1.1 * smoothstep(0.25, 0.6, p.foliage)
        r[.lakeReflection] = 1.5 * p.mirror * smoothstep(0.3, 0.7, p.horizonConfidence)
        if p.isDark {
            r[.nightCity] = 0.8 + 1.0 * smoothstep(0.01, 0.06, p.saturatedHighlights)
            r[.sky, default: 0] -= 0.5
            r[.sunset, default: 0] -= 0.3
        }
        // Text-heavy frames.
        r[.document] = 2.5 * smoothstep(0.15, 0.4, e.subject.textCoverage)
        // A large pet box is strong evidence.
        if let pet = e.subject.petBoxes.map(\.area).max() { r[.pet] = 2.0 * smoothstep(0.03, 0.15, pet) }
        // Landscape needs a horizon or sky; penalise landscape classes otherwise.
        let open = max(skyish, p.horizonConfidence)
        for k in [SceneKind.mountain, .coast, .sky, .sunset] {
            r[k, default: 0] -= 0.8 * (1 - open)
        }
        return r
    }

    /// Faces/bodies large enough to be the photo's subject.
    func isPeopleDominant(_ s: SubjectEvidence) -> Bool {
        if s.largestFaceArea >= 0.012 { return true }        // face ≥ ~11% of frame width
        if s.largestBodyArea >= 0.12 { return true }
        if s.prominentPeople >= 2 && s.largestFaceArea >= 0.005 { return true }
        return false
    }

    func softmax(_ logits: [SceneKind: Double]) -> [SceneKind: Double] {
        let m = logits.values.max() ?? 0
        var exps: [SceneKind: Double] = [:]
        var sum = 0.0
        for (k, v) in logits { let x = exp(v - m); exps[k] = x; sum += x }
        return exps.mapValues { $0 / sum }
    }
}
