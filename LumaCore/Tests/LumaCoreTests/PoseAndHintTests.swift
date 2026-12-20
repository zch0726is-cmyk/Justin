import XCTest
@testable import LumaCore

/// Builds a front-facing standing person with stiff arms, centred, full body.
func standingPerson(cx: Double = 0.5, scale: Double = 1, shoulderTilt: Double = 0,
                    ankles: Bool = true, faceYaw: Double = 0) -> Person {
    func p(_ x: Double, _ y: Double) -> Keypoint { Keypoint(NPoint(cx + x * scale, 0.1 + y * scale), 0.9) }
    var j: [Joint: Keypoint] = [
        .nose: p(0, 0.06), .leftEye: p(0.02, 0.05), .rightEye: p(-0.02, 0.05),
        .neck: p(0, 0.14), .leftShoulder: p(0.09, 0.15 - shoulderTilt), .rightShoulder: p(-0.09, 0.15 + shoulderTilt),
        .leftElbow: p(0.1, 0.3), .rightElbow: p(-0.1, 0.3), .leftWrist: p(0.1, 0.44), .rightWrist: p(-0.1, 0.44),
        .root: p(0, 0.42), .leftHip: p(0.06, 0.42), .rightHip: p(-0.06, 0.42),
        .leftKnee: p(0.06, 0.6), .rightKnee: p(-0.06, 0.6),
    ]
    if ankles { j[.leftAnkle] = p(0.06, 0.78); j[.rightAnkle] = p(-0.06, 0.78) }
    let face = FaceInfo(box: NRect(x: cx - 0.04 * scale, y: 0.1, width: 0.08 * scale, height: 0.09 * scale),
                        yaw: faceYaw, pitch: 0, roll: 0)
    return Person(joints: j, face: face)
}

final class PoseAdvisorTests: XCTestCase {
    let advisor = PoseAdvisor()

    func testStiffFrontalPoseGetsPostureTips() {
        let hints = advisor.advise(people: [standingPerson()], spatial: SpatialContext())
        let ids = Set(hints.map(\.id))
        XCTAssertTrue(ids.contains("turn-body"), "\(ids)")
        XCTAssertTrue(ids.contains("arms"), "\(ids)")
        XCTAssertTrue(ids.contains("weight"), "\(ids)")
    }

    func testTiltedShoulders() {
        let hints = advisor.advise(people: [standingPerson(shoulderTilt: 0.025)], spatial: SpatialContext())
        XCTAssertTrue(hints.contains { $0.id == "shoulders-level" })
    }

    func testCutAtKneeIsFirst() {
        // Large person whose ankles fall outside the frame.
        var person = standingPerson(scale: 1.3, ankles: false)
        person.joints[.leftKnee] = Keypoint(NPoint(0.58, 0.9), 0.8)
        let hints = advisor.advise(people: [person], spatial: SpatialContext())
        XCTAssertEqual(hints.first?.id, "cut-knee")
    }

    func testFaceAway() {
        let hints = advisor.advise(people: [standingPerson(faceYaw: 50)], spatial: SpatialContext())
        XCTAssertTrue(hints.contains { $0.id == "face-camera" })
    }

    func testSideLightPicksBrightSideText() {
        var s = SpatialContext(); s.light = .left
        let h = advisor.advise(people: [standingPerson()], spatial: s).first { $0.id == "turn-body" }
        XCTAssertEqual(h?.text, "身体侧转一点，脸朝光亮的一侧")
    }

    func testGroupEdgeAndOverlap() {
        let a = standingPerson(cx: 0.03)
        var b = standingPerson(cx: 0.5)
        let c = standingPerson(cx: 0.54)
        b.face?.yaw = 0
        let ids = Set(advisor.advise(people: [a, b, c], spatial: SpatialContext()).map(\.id))
        XCTAssertTrue(ids.contains("group-edge"))
        XCTAssertTrue(ids.contains("group-stagger"))
    }

    func testNoPeopleNoHints() {
        XCTAssertTrue(advisor.advise(people: [], spatial: SpatialContext()).isEmpty)
    }
}

final class HintPresenterTests: XCTestCase {
    let arms = PoseHint("arms", "一只手轻搭腰侧，另一只手放松", .posture, 45)
    let turn = PoseHint("turn-body", "肩膀向内转，手臂自然放松", .posture, 40)
    let cut = PoseHint("cut-knee", "画面切在膝盖", .framing, 5)

    // Regression: in 0.12 pose tips never showed until the user tapped the cycle button.
    func testPoseTipShowsAutomatically() {
        var p = HintPresenter()
        var d: HintDisplay!
        for i in 0..<10 { d = p.update(time: Double(i) * 0.1, poseHints: [turn, arms], composition: "构图就位", deviceMotion: 0) }
        XCTAssertEqual(d.hintID, "turn-body")
    }

    // Regression: list length changes must not change what the user selected.
    func testSelectionSurvivesListChanges() {
        var p = HintPresenter()
        var t = 0.0
        for _ in 0..<10 { _ = p.update(time: t, poseHints: [turn, arms], composition: "c", deviceMotion: 0); t += 0.1 }
        p.cycle()   // turn -> arms
        var d = p.update(time: t, poseHints: [turn, arms], composition: "c", deviceMotion: 0)
        XCTAssertEqual(d.hintID, "arms")
        // A single frame with a shorter list (dropped detection) keeps the selection.
        t += 0.1
        d = p.update(time: t, poseHints: [arms], composition: "c", deviceMotion: 0)
        XCTAssertEqual(d.hintID, "arms")
        t += 0.1
        d = p.update(time: t, poseHints: [turn, arms, cut], composition: "c", deviceMotion: 0)
        XCTAssertEqual(d.hintID, "arms")
    }

    // Regression: motion replaced the whole hint with "动态抓拍" in 0.12.
    func testMotionShowsBadgeNotReplacement() {
        var p = HintPresenter()
        var d: HintDisplay!
        for i in 0..<10 { d = p.update(time: Double(i) * 0.1, poseHints: [turn], composition: "c", deviceMotion: 2.0) }
        XCTAssertEqual(d.hintID, "turn-body")
        XCTAssertEqual(d.badge, "保持稳定")
    }

    func testSingleFrameDropoutDoesNotFlicker() {
        var p = HintPresenter()
        var t = 0.0
        var shown: [String?] = []
        for i in 0..<30 {
            let hints = i % 5 == 4 ? [] : [turn]    // detection drops every 5th frame
            shown.append(p.update(time: t, poseHints: hints, composition: "c", deviceMotion: 0).hintID)
            t += 0.1
        }
        XCTAssertEqual(Set(shown.suffix(25)), ["turn-body"])
    }

    func testUrgentTipCutsIn() {
        var p = HintPresenter()
        var t = 0.0
        for _ in 0..<8 { _ = p.update(time: t, poseHints: [arms], composition: "c", deviceMotion: 0); t += 0.1 }
        var d: HintDisplay!
        for _ in 0..<6 { d = p.update(time: t, poseHints: [arms, cut], composition: "c", deviceMotion: 0); t += 0.1 }
        XCTAssertEqual(d.hintID, "cut-knee")
    }

    func testCycleReachesCompositionAndBack() {
        var p = HintPresenter()
        var t = 0.0
        for _ in 0..<10 { _ = p.update(time: t, poseHints: [turn], composition: "构图就位", deviceMotion: 0); t += 0.1 }
        p.cycle()
        let d = p.update(time: t, poseHints: [turn], composition: "构图就位", deviceMotion: 0)
        XCTAssertNil(d.hintID)
        XCTAssertEqual(d.text, "构图就位")
        p.cycle()
        XCTAssertEqual(p.update(time: t + 0.1, poseHints: [turn], composition: "构图就位", deviceMotion: 0).hintID, "turn-body")
    }
}
