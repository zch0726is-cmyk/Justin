import XCTest
@testable import LumaCore

final class SpatialTests: XCTestCase {
    func grid(_ f: (Double, Double) -> Double) -> LumaGrid {
        var v: [Double] = []
        for r in 0..<8 { for c in 0..<8 { v.append(f((Double(c) + 0.5) / 8, (Double(r) + 0.5) / 8)) } }
        return LumaGrid(columns: 8, rows: 8, values: v)
    }

    func testBacklitDetected() {
        var i = SpatialInput()
        let face = NRect(x: 0.375, y: 0.25, width: 0.25, height: 0.25)
        i.faces = [face]; i.subject = face
        i.grid = grid { x, y in face.contains(NPoint(x, y)) ? 0.15 : 0.85 }
        XCTAssertEqual(SpatialAnalyzer.analyze(i).light, .back)
    }

    func testSideLight() {
        var i = SpatialInput()
        let face = NRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5)
        i.faces = [face]; i.subject = face
        i.grid = grid { x, _ in x < 0.5 ? 0.7 : 0.3 }
        XCTAssertEqual(SpatialAnalyzer.analyze(i).light, .left)
    }

    func testThirdsOffsetPointsToNearestPowerPoint() {
        var i = SpatialInput()
        i.subject = NRect(x: 0.45, y: 0.45, width: 0.1, height: 0.1)
        let c = SpatialAnalyzer.analyze(i)
        XCTAssertEqual(abs(c.thirdsOffset.x), 0.5 - 1.0 / 3, accuracy: 1e-9)
    }

    func testHorizonOnThird() {
        var i = SpatialInput(); i.horizonY = 0.66; i.horizonConfidence = 0.9
        XCTAssertTrue(SpatialAnalyzer.analyze(i).horizonOnThird)
    }
}

final class StyleTests: XCTestCase {
    func testOriginalIsNearIdentity() {
        var r = StyleRecipe(); r.contrast = 0; r.vibrance = 0
        let out = r.apply((0.3, 0.5, 0.7))
        XCTAssertEqual(out.0, 0.3, accuracy: 1e-9)
        XCTAssertEqual(out.1, 0.5, accuracy: 1e-9)
        XCTAssertEqual(out.2, 0.7, accuracy: 1e-9)
    }

    func testCubeLayoutAndRange() {
        let n = 9
        let cube = StyleRecipe.preset(.amber).cube(dimension: n)
        XCTAssertEqual(cube.count, n * n * n * 4)
        XCTAssertTrue(cube.allSatisfy { $0 >= 0 && $0 <= 1 })
        XCTAssertEqual(StyleRecipe.preset(.amber).cubeData(dimension: n).count, n * n * n * 16)
    }

    func testMonoHasNoChroma() {
        let out = StyleRecipe.preset(.mono).apply((0.8, 0.2, 0.1))
        XCTAssertEqual(out.0, out.1, accuracy: 1e-9)
        XCTAssertEqual(out.1, out.2, accuracy: 1e-9)
    }

    func testAmberIsWarmer() {
        let out = StyleRecipe.preset(.amber).apply((0.5, 0.5, 0.5))
        XCTAssertGreaterThan(out.0, out.2)
    }

    func testMixZeroRemovesLook() {
        let r = StyleRecipe.preset(.neon).tuned(ColourTune(mix: 0))
        let out = r.apply((0.4, 0.5, 0.6))
        XCTAssertEqual(out.0, 0.4, accuracy: 1e-6)
        XCTAssertEqual(out.2, 0.6, accuracy: 1e-6)
    }

    func testAutomaticStyle() {
        XCTAssertEqual(StyleKind.automatic(for: .nightCity, photometry: Photometry()), .neon)
        XCTAssertEqual(StyleKind.automatic(for: .general, photometry: Photometry()), .original)
    }
}

final class AestheticTests: XCTestCase {
    func testCropMustEarnResolution() {
        let sel = CropSelector()
        let full = CropSelector.Candidate(rect: .unit, score: 0.70)
        let tight = CropSelector.Candidate(rect: NRect(x: 0.1, y: 0.1, width: 0.8, height: 0.8), score: 0.72)
        // 36% area lost for +0.02: keep full frame.
        XCTAssertEqual(sel.choose([full, tight], imagePixels: 48e6), .unit)
        let better = CropSelector.Candidate(rect: NRect(x: 0.05, y: 0.05, width: 0.9, height: 0.9), score: 0.85)
        XCTAssertEqual(sel.choose([full, better], imagePixels: 48e6), better.rect)
    }

    func testCropNeverBelowMinimumPixels() {
        let sel = CropSelector()
        let full = CropSelector.Candidate(rect: .unit, score: 0.5)
        let crop = CropSelector.Candidate(rect: NRect(x: 0.1, y: 0.1, width: 0.85, height: 0.85), score: 0.95)
        XCTAssertEqual(sel.choose([full, crop], imagePixels: 10e6), .unit)   // 7.2 MP < 8 MP
    }

    func testBestOfBurstPrefersOpenEyes() {
        var a = AestheticSignals(); a.model = 0.7; a.eyesOpen = 0.05; a.sharpness = 0.9
        var b = AestheticSignals(); b.model = 0.68; b.eyesOpen = 0.9; b.sharpness = 0.85
        let f = AestheticFusion()
        XCTAssertEqual(f.best(of: [(a, SpatialContext()), (b, SpatialContext())], scene: .portrait), 1)
    }

    func testPlanBuilderUsesCommittedScene() {
        var builder = PlanBuilder()
        var s = SubjectEvidence()
        s.faces = [NRect(x: 0.4, y: 0.2, width: 0.15, height: 0.15)]
        s.bodies = [NRect(x: 0.3, y: 0.15, width: 0.4, height: 0.8)]
        let ev = SceneEvidence(labels: [Label("people", 0.8)], subject: s)
        var plan: ShotPlan!
        for i in 0..<20 {
            plan = builder.build(evidence: ev, people: [standingPerson()], spatialInput: SpatialInput(),
                                 time: Double(i) * 0.1).plan
        }
        XCTAssertEqual(plan.scene, .portrait)
        XCTAssertFalse(plan.poseHints.isEmpty)
        // One food frame must not change scene, poses or style.
        let food = SceneEvidence(labels: [Label("food", 0.9)])
        let next = builder.build(evidence: food, people: [], spatialInput: SpatialInput(), time: 2.1).plan
        XCTAssertEqual(next.scene, .portrait)
        XCTAssertEqual(next.style, plan.style)
    }
}
