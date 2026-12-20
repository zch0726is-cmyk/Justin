import Foundation

/// Body joints, mirroring `VNHumanBodyPoseObservation.JointName` (map explicitly,
/// Vision's raw keys differ). Left/right are the person's own sides.
public enum Joint: String, CaseIterable, Sendable {
    case nose, leftEye = "left_eye", rightEye = "right_eye", leftEar = "left_ear", rightEar = "right_ear"
    case neck, leftShoulder = "left_shoulder", rightShoulder = "right_shoulder"
    case leftElbow = "left_elbow", rightElbow = "right_elbow", leftWrist = "left_wrist", rightWrist = "right_wrist"
    case root, leftHip = "left_hip", rightHip = "right_hip"
    case leftKnee = "left_knee", rightKnee = "right_knee", leftAnkle = "left_ankle", rightAnkle = "right_ankle"
}

public struct Keypoint: Equatable, Sendable {
    public var point: NPoint          // normalized, top-left origin (convert from Vision's bottom-left!)
    public var confidence: Double
    public init(_ point: NPoint, _ confidence: Double) { self.point = point; self.confidence = confidence }
}

public struct FaceInfo: Equatable, Sendable {
    public var box: NRect
    public var yaw: Double?           // degrees, 0 = facing camera
    public var pitch: Double?         // degrees, + = chin up
    public var roll: Double?          // degrees
    public init(box: NRect, yaw: Double? = nil, pitch: Double? = nil, roll: Double? = nil) {
        self.box = box; self.yaw = yaw; self.pitch = pitch; self.roll = roll
    }
}

public struct Person: Equatable, Sendable {
    public var joints: [Joint: Keypoint]
    public var face: FaceInfo?
    public init(joints: [Joint: Keypoint], face: FaceInfo? = nil) { self.joints = joints; self.face = face }

    /// Joint if detected with enough confidence. Vision's body pose confidence
    /// fluctuates a lot frame to frame; 0.12 dropped joints below 0.35, which
    /// made rules flicker. Use a lower gate here and rely on temporal smoothing.
    public func j(_ name: Joint, min: Double = 0.2) -> NPoint? {
        guard let k = joints[name], k.confidence >= min else { return nil }
        return k.point
    }

    public var box: NRect? {
        let pts = joints.values.filter { $0.confidence >= 0.2 }.map(\.point)
        guard !pts.isEmpty else { return face?.box }
        let xs = pts.map(\.x), ys = pts.map(\.y)
        var r = NRect(x: xs.min()!, y: ys.min()!, width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        if let f = face?.box { r = r.union(f) }
        return r
    }
}

public struct PoseHint: Equatable, Hashable, Sendable {
    public enum Kind: String, Sendable { case framing, posture, expression, group }
    /// Stable identifier, used by the presenter to keep the user's selection.
    public let id: String
    public let text: String
    public let kind: Kind
    /// Lower = shown first.
    public let priority: Int
    public init(_ id: String, _ text: String, _ kind: Kind, _ priority: Int) {
        self.id = id; self.text = text; self.kind = kind; self.priority = priority
    }
}

/// Generates posing / standing advice from body pose, face angles and the
/// spatial context. Pure function of one frame; `PoseHintPresenter` adds the
/// temporal behaviour.
public struct PoseAdvisor: Sendable {
    public init() {}

    public func advise(people: [Person], spatial: SpatialContext) -> [PoseHint] {
        let subjects = people.filter { ($0.box?.area ?? 0) >= 0.02 || ($0.face?.box.area ?? 0) >= 0.003 }
        guard !subjects.isEmpty else { return [] }
        var out: [PoseHint] = []
        if subjects.count == 1 {
            out += single(subjects[0], spatial: spatial)
        } else {
            out += group(subjects, spatial: spatial)
        }
        // De-duplicate by id, sort by priority.
        var seen = Set<String>()
        return out.filter { seen.insert($0.id).inserted }.sorted { $0.priority < $1.priority }
    }

    // MARK: single person

    func single(_ p: Person, spatial: SpatialContext) -> [PoseHint] {
        var h: [PoseHint] = []

        // Framing: never cut at joints, keep headroom.
        if let cut = jointCut(p) { h.append(cut) }
        if let f = p.face?.box, f.minY < 0.03 {
            h.append(PoseHint("headroom", "镜头稍向上移，给头顶留白", .framing, 10))
        }

        // Face direction / expression.
        if let yaw = p.face?.yaw, abs(yaw) > 35 {
            h.append(PoseHint("face-camera", "让脸部朝向镜头", .expression, 20))
        }
        if let pitch = p.face?.pitch, pitch > 12 {
            h.append(PoseHint("chin-down", "下巴微收，眼睛看向镜头上方", .expression, 30))
        }

        // Light on the face.
        switch spatial.light {
        case .back:
            h.append(PoseHint("face-light", "转身面向光源，让脸亮起来", .posture, 25))
        case .flat:
            if p.face != nil { h.append(PoseHint("side-light", "脸微侧，让亮光落在一侧脸颊", .expression, 60)) }
        default: break
        }

        // Posture.
        if let ls = p.j(.leftShoulder), let rs = p.j(.rightShoulder) {
            let tilt = abs(tiltDegrees(ls, rs))
            let headRoll = abs(p.face?.roll ?? 0)
            if tilt > 7 && headRoll < 15 {
                h.append(PoseHint("shoulders-level", "放松较高的肩膀，头稍微回正", .posture, 35))
            }
            if let torso = torsoLength(p) {
                let width = ls.distance(to: rs)
                // Frontal adult: shoulder breadth / shoulder-to-hip ≈ 0.7–0.8;
                // a 45° turn projects it to ≈ 0.5. 0.62 separates the two.
                if width / torso > 0.62 {
                    let text: String
                    switch spatial.light {
                    case .left, .right: text = "身体侧转一点，脸朝光亮的一侧"
                    default: text = "肩膀向内转，手臂自然放松"
                    }
                    h.append(PoseHint("turn-body", text, .posture, 40))
                }
                if armsStiff(p, torso: torso) {
                    h.append(PoseHint("arms", "一只手轻搭腰侧，另一只手放松", .posture, 45))
                }
                if fullBody(p), feetSquare(p, torso: torso) {
                    h.append(PoseHint("weight", "重心放在后脚，前脚自然点地", .posture, 50))
                }
            }
        }

        if h.isEmpty, p.face != nil {
            h.append(PoseHint("relax", "肩膀放松，下巴微收，看向远处", .expression, 80))
            h.append(PoseHint("collar", "一只手轻扶衣领，目光回到镜头", .expression, 85))
        }
        return h
    }

    /// Frame edge passing through knees/ankles (or elbows) looks amputated.
    func jointCut(_ p: Person) -> PoseHint? {
        let bottom = 0.985
        let hasKnee = p.j(.leftKnee) != nil || p.j(.rightKnee) != nil
        let ankles = [p.j(.leftAnkle, min: 0.1), p.j(.rightAnkle, min: 0.1)].compactMap { $0 }
        if hasKnee {
            let kneeY = [p.j(.leftKnee), p.j(.rightKnee)].compactMap { $0?.y }.max() ?? 0
            if ankles.isEmpty && kneeY > 0.8 {
                return PoseHint("cut-knee", "画面切在膝盖，后退一步或稍向上抬镜头", .framing, 5)
            }
            if let ay = ankles.map(\.y).max(), ay > bottom - 0.02 {
                return PoseHint("cut-ankle", "脚被画面切到，镜头稍向下压，把脚拍完整", .framing, 6)
            }
        }
        return nil
    }

    func torsoLength(_ p: Person) -> Double? {
        let shoulder: NPoint? = {
            if let l = p.j(.leftShoulder), let r = p.j(.rightShoulder) { return .mid(l, r) }
            return p.j(.neck)
        }()
        let hip: NPoint? = {
            if let l = p.j(.leftHip), let r = p.j(.rightHip) { return .mid(l, r) }
            return p.j(.root)
        }()
        guard let s = shoulder, let h = hip else { return nil }
        let d = s.distance(to: h)
        return d > 0.02 ? d : nil
    }

    func armsStiff(_ p: Person, torso: Double) -> Bool {
        func straightDown(_ sh: Joint, _ el: Joint, _ wr: Joint, _ hip: Joint) -> Bool {
            guard let s = p.j(sh), let e = p.j(el), let w = p.j(wr), let hp = p.j(hip) else { return false }
            let angle = jointAngle(s, e, w)
            return angle > 160 && w.y > e.y && abs(w.x - hp.x) < 0.35 * torso
        }
        return straightDown(.leftShoulder, .leftElbow, .leftWrist, .leftHip)
            && straightDown(.rightShoulder, .rightElbow, .rightWrist, .rightHip)
    }

    func fullBody(_ p: Person) -> Bool {
        p.j(.leftAnkle) != nil && p.j(.rightAnkle) != nil && (p.j(.nose) != nil || p.face != nil)
    }

    func feetSquare(_ p: Person, torso: Double) -> Bool {
        guard let la = p.j(.leftAnkle), let ra = p.j(.rightAnkle) else { return false }
        // Both ankles on the same line = weight on both feet, stiff stance.
        return abs(la.y - ra.y) < 0.12 * torso
    }

    // MARK: groups

    func group(_ people: [Person], spatial: SpatialContext) -> [PoseHint] {
        var h: [PoseHint] = []
        let faces = people.compactMap { $0.face?.box }
        if faces.contains(where: { $0.minX < 0.03 || $0.maxX > 0.97 }) {
            h.append(PoseHint("group-edge", "边缘的人往中间靠一点", .group, 10))
        }
        if let top = faces.map(\.minY).min(), top < 0.03 {
            h.append(PoseHint("headroom", "镜头稍向上移，给头顶留白", .framing, 12))
        }
        if overlapping(faces) {
            h.append(PoseHint("group-stagger", "前后错开半个肩宽，脸都露出来", .group, 15))
        }
        let away = people.compactMap { $0.face?.yaw }.filter { abs($0) > 30 }.count
        if away > 0 {
            h.append(PoseHint("group-look", "保持队形，大家一起看镜头", .group, 20))
        }
        if people.count == 2 && away == 0 {
            h.append(PoseHint("pair-glance", "互相看一眼，再一起看镜头", .expression, 70))
        }
        if spatial.light == .back {
            h.append(PoseHint("face-light", "转身面向光源，让脸亮起来", .posture, 25))
        }
        return h
    }

    func overlapping(_ faces: [NRect]) -> Bool {
        for i in faces.indices {
            for k in faces.indices where k > i {
                // Expand faces a little: heads touching usually means one is hidden.
                let a = faces[i].insetBy(dx: -faces[i].width * 0.15, dy: -faces[i].height * 0.1)
                let b = faces[k].insetBy(dx: -faces[k].width * 0.15, dy: -faces[k].height * 0.1)
                if a.intersection(b).area > 0.15 * min(a.area, b.area) { return true }
            }
        }
        return false
    }
}

/// Angle at b (degrees) formed by a-b-c.
func jointAngle(_ a: NPoint, _ b: NPoint, _ c: NPoint) -> Double {
    let v1 = a - b, v2 = c - b
    let n = hypot(v1.x, v1.y) * hypot(v2.x, v2.y)
    guard n > 0 else { return 180 }
    let cosv = clamp((v1.x * v2.x + v1.y * v2.y) / n, -1, 1)
    return acos(cosv) * 180 / .pi
}
