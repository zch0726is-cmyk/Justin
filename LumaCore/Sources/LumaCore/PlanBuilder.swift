import Foundation

/// Everything the UI and the developer need for one frame, built from a
/// *committed* scene so advice, poses, style and crop always agree.
public struct ShotPlan: Equatable, Sendable {
    public var scene: SceneKind
    public var sceneConfidence: Double
    public var composition: String
    public var poseHints: [PoseHint]
    public var style: StyleKind
    public var spatial: SpatialContext
    public var ready: Bool                 // composition is good: "构图就位"
}

/// Camera-movement advice from the committed scene and the spatial context.
public struct CompositionAdvisor: Sendable {
    public var tolerance: Double = 0.06
    public init() {}

    public func advise(scene: SceneKind, spatial s: SpatialContext) -> (text: String, ready: Bool) {
        if abs(s.horizonTilt) > 2.5 && (scene.isLandscape || scene == .architecture) {
            return ("保持水平，画面向\(s.horizonTilt > 0 ? "左" : "右")转一点", false)
        }
        if scene.involvesPeople {
            if let hr = s.headroom, hr > 0.3, s.subjectScale > 0.05 { return ("镜头稍向下移，减少头顶空白", false) }
            if s.subject != nil {
                if s.thirdsOffset.x > tolerance { return ("人物往画面右侧挪一点", false) }
                if s.thirdsOffset.x < -tolerance { return ("人物往画面左侧挪一点", false) }
            }
            return ("构图就位，保持这个位置", true)
        }
        if scene.isLandscape {
            if scene == .lakeReflection { return ("有倒影时把水线放在中央", false) }
            if !s.horizonOnThird && scene != .forest { return (SceneKind.sky.compositionTip, false) }
            if s.edgeClutter > 0.5 { return ("避开边缘零碎的树枝", false) }
            return ("构图就位，保持水平", true)
        }
        if let _ = s.subject {
            if s.thirdsOffset.x > tolerance { return ("镜头稍向左移", false) }
            if s.thirdsOffset.x < -tolerance { return ("镜头稍向右移", false) }
            if s.thirdsOffset.y > tolerance { return ("镜头稍向上移", false) }
            if s.thirdsOffset.y < -tolerance { return ("镜头稍向下移", false) }
            return ("构图就位，保持这个位置", true)
        }
        return (scene.compositionTip, false)
    }
}

/// Glue: decision → stabilizer → plan. One instance per camera session.
public struct PlanBuilder: Sendable {
    public var fusion = SceneFusion()
    public var stabilizer = SceneStabilizer()
    public var composition = CompositionAdvisor()
    public var poses = PoseAdvisor()
    public var hints = HintPresenter()

    public init() {}

    public mutating func build(evidence: SceneEvidence, people: [Person], spatialInput: SpatialInput,
                               time: Double) -> (plan: ShotPlan, decision: SceneDecision) {
        let decision = fusion.decide(evidence)
        let scene = stabilizer.feed(decision, at: time)
        let spatial = SpatialAnalyzer.analyze(spatialInput)
        // Poses only for a committed people scene; never from an unconfirmed frame.
        let poseHints = scene.involvesPeople ? poses.advise(people: people, spatial: spatial) : []
        let (text, ready) = composition.advise(scene: scene, spatial: spatial)
        let plan = ShotPlan(scene: scene, sceneConfidence: stabilizer.smoothed[scene] ?? 0,
                            composition: text, poseHints: poseHints,
                            style: StyleKind.automatic(for: scene, photometry: evidence.photometry),
                            spatial: spatial, ready: ready)
        return (plan, decision)
    }
}
