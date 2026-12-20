import XCTest
@testable import LumaCore

final class SceneTests: XCTestCase {
    let fusion = SceneFusion()

    // Regression: 0.12 matched "sky" inside "skyscraper" and checked scenery first.
    func testSkyscraperIsArchitectureNotLandscape() {
        let e = SceneEvidence(labels: [Label("skyscraper", 0.82), Label("building", 0.6),
                                       Label("sky", 0.35), Label("cityscape", 0.3)])
        let d = fusion.decide(e)
        XCTAssertEqual(d.top, .architecture)
    }

    // Regression: "houseplant" contained "plant" → scenery in 0.12.
    func testHouseplantIsNotForest() {
        let e = SceneEvidence(labels: [Label("houseplant", 0.7), Label("room", 0.5), Label("interior", 0.3)])
        let d = fusion.decide(e)
        XCTAssertEqual(d.top, .indoor)
    }

    // Regression: a weak scenery label beat a strong food label because the
    // scenery keyword list was checked first.
    func testStrongFoodBeatsWeakScenery() {
        let e = SceneEvidence(labels: [Label("food", 0.9), Label("dish", 0.7), Label("plant", 0.16), Label("water", 0.2)])
        XCTAssertEqual(fusion.decide(e).top, .food)
    }

    func testVoteMatchingIsWholeToken() {
        let map = VisionLabelMap.standard
        XCTAssertTrue(map.votes(for: "skyscraper").allSatisfy { $0.scene != .sky })
        XCTAssertEqual(map.votes(for: "car_seat"), [])
        XCTAssertTrue(map.votes(for: "sunset_sunrise").contains { $0.scene == .sunset })
        XCTAssertTrue(map.votes(for: "snowy_mountain").contains { $0.scene == .snow })
        XCTAssertTrue(map.votes(for: "snowy_mountain").contains { $0.scene == .mountain })
    }

    func testTinyPeopleInLandscapeStayLandscape() {
        var s = SubjectEvidence()
        s.faces = [NRect(x: 0.5, y: 0.6, width: 0.02, height: 0.02)]
        s.bodies = [NRect(x: 0.49, y: 0.6, width: 0.04, height: 0.12)]
        var p = Photometry(); p.skyFraction = 0.35; p.horizonConfidence = 0.8
        let e = SceneEvidence(labels: [Label("mountain", 0.8), Label("people", 0.4), Label("sky", 0.5)],
                              photometry: p, subject: s)
        let d = fusion.decide(e)
        XCTAssertEqual(d.top, .mountain)
        XCTAssertFalse(d.peopleDominant)
    }

    func testBigFaceIsPortraitEvenOutdoors() {
        var s = SubjectEvidence()
        s.faces = [NRect(x: 0.35, y: 0.2, width: 0.18, height: 0.14)]
        s.bodies = [NRect(x: 0.25, y: 0.15, width: 0.45, height: 0.8)]
        var p = Photometry(); p.skyFraction = 0.3
        let e = SceneEvidence(labels: [Label("beach", 0.6), Label("sky", 0.5), Label("people", 0.6)],
                              photometry: p, subject: s)
        XCTAssertEqual(fusion.decide(e).top, .portrait)
    }

    func testGroupNeedsTwoProminentPeople() {
        var s = SubjectEvidence()
        s.faces = [NRect(x: 0.2, y: 0.3, width: 0.1, height: 0.1), NRect(x: 0.6, y: 0.3, width: 0.1, height: 0.1)]
        XCTAssertEqual(fusion.decide(SceneEvidence(labels: [Label("people", 0.8)], subject: s)).top, .group)
    }

    func testModelDominatesWhenPresent() {
        var probs = [SceneKind: Double]()
        for k in SceneKind.allCases { probs[k] = 0.005 }
        probs[.coast] = 0.9
        var p = Photometry(); p.skyFraction = 0.3; p.horizonConfidence = 0.9
        let e = SceneEvidence(model: probs, labels: [Label("sky", 0.6)], photometry: p)
        XCTAssertEqual(fusion.decide(e).top, .coast)
    }

    func testNoEvidenceIsGeneral() {
        XCTAssertEqual(fusion.decide(SceneEvidence()).top, .general)
    }

    func testNightNeon() {
        var p = Photometry(); p.isDark = true; p.saturatedHighlights = 0.08
        let e = SceneEvidence(labels: [Label("street", 0.4), Label("neon", 0.5)], photometry: p)
        XCTAssertEqual(fusion.decide(e).top, .nightCity)
    }
}

final class StabilizerTests: XCTestCase {
    func decision(_ k: SceneKind, _ p: Double) -> SceneDecision {
        var probs = [SceneKind: Double]()
        let rest = (1 - p) / Double(SceneKind.allCases.count - 1)
        for c in SceneKind.allCases { probs[c] = c == k ? p : rest }
        return SceneDecision(probabilities: probs, top: k, confidence: p, margin: p - rest, peopleDominant: false)
    }

    // Regression: 0.12 switched after 2 frames, so alternating frames flickered.
    func testAlternatingFramesDoNotFlicker() {
        var s = SceneStabilizer()
        var t = 0.0
        s.feed(decision(.architecture, 0.6), at: t)
        var switches = 0
        var last = s.committed
        for i in 0..<40 {
            t += 0.1
            let k: SceneKind = i % 2 == 0 ? .sky : .architecture
            s.feed(decision(k, 0.55), at: t)
            if s.committed != last { switches += 1; last = s.committed }
        }
        XCTAssertEqual(switches, 0)
        XCTAssertEqual(s.committed, .architecture)
    }

    func testSustainedChangeCommits() {
        var s = SceneStabilizer()
        var t = 0.0
        s.feed(decision(.street, 0.7), at: t)
        for _ in 0..<30 { t += 0.1; s.feed(decision(.food, 0.7), at: t) }
        XCTAssertEqual(s.committed, .food)
    }

    func testStrongChangeIsFast() {
        var s = SceneStabilizer()
        var t = 0.0
        for _ in 0..<20 { s.feed(decision(.street, 0.7), at: t); t += 0.1 }
        var committedAfter: Double?
        let start = t
        for _ in 0..<20 {
            s.feed(decision(.food, 0.95), at: t)
            if s.committed == .food && committedAfter == nil { committedAfter = t - start }
            t += 0.1
        }
        XCTAssertNotNil(committedAfter)
        XCTAssertLessThan(committedAfter!, 1.0)
    }

    func testGapResets() {
        var s = SceneStabilizer()
        s.feed(decision(.street, 0.8), at: 0)
        s.feed(decision(.food, 0.8), at: 10)
        XCTAssertEqual(s.committed, .food)
    }
}
