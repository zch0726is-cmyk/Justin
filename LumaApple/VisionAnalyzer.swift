// iOS only. One analysis pass over a viewfinder frame: runs all Vision / Core ML
// requests in a single handler and converts results into LumaCore inputs.
//
// Replaces the label/pose part of 0.12's `VisionGuide.read(_:iso:seconds:bias:still:mode:)`.
import Vision
import CoreVideo
import CoreImage
import LumaCore

struct FrameAnalysis: Sendable {
    var evidence: SceneEvidence
    var people: [LumaCore.Person]
    var spatial: SpatialInput
}

final class VisionAnalyzer: @unchecked Sendable {
    private let scene = SceneModelRunner()

    // Reused requests (cheap to keep, avoids re-allocating per frame).
    private let classify = VNClassifyImageRequest()
    private let faces: VNDetectFaceRectanglesRequest = {
        let r = VNDetectFaceRectanglesRequest()
        r.revision = VNDetectFaceRectanglesRequestRevision3   // yaw / pitch / roll
        return r
    }()
    private let bodies: VNDetectHumanRectanglesRequest = {
        let r = VNDetectHumanRectanglesRequest()
        r.upperBodyOnly = false
        return r
    }()
    private let pose = VNDetectHumanBodyPoseRequest()
    private let saliency = VNGenerateAttentionBasedSaliencyImageRequest()
    private let animals = VNRecognizeAnimalsRequest()
    private let horizon = VNDetectHorizonRequest()

    /// - Parameters:
    ///   - buffer: viewfinder frame (already rotated to portrait by the connection).
    ///   - photometry: values from the existing C photometry (`LMLight`), see `Photometry(light:)`.
    func analyze(_ buffer: CVPixelBuffer, photometry: Photometry) -> FrameAnalysis {
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: .up)
        var requests: [VNRequest] = [classify, faces, bodies, pose, saliency, animals, horizon]
        if let s = scene.visionRequest { requests.append(s) }
        try? handler.perform(requests)

        // Labels: keep all with their confidence; matching happens in LumaCore.
        let labels = (classify.results ?? []).prefix(30).map { LumaCore.Label($0.identifier, Double($0.confidence)) }

        let faceInfos: [FaceInfo] = (faces.results ?? []).map {
            FaceInfo(box: topLeft($0.boundingBox),
                     yaw: $0.yaw.map { $0.doubleValue * 180 / .pi },
                     pitch: $0.pitch.map { $0.doubleValue * 180 / .pi },
                     roll: $0.roll.map { $0.doubleValue * 180 / .pi })
        }
        let bodyBoxes = (bodies.results ?? []).filter { $0.confidence > 0.3 }.map { topLeft($0.boundingBox) }
        let salient = ((saliency.results?.first)?.salientObjects ?? []).map { topLeft($0.boundingBox) }
        let pets = (animals.results ?? []).filter { $0.confidence > 0.5 }.map { topLeft($0.boundingBox) }

        var subject = SubjectEvidence()
        subject.faces = faceInfos.map(\.box)
        subject.bodies = bodyBoxes
        subject.salient = salient.max { $0.area < $1.area }
        subject.petBoxes = pets

        let people = (pose.results ?? []).map { obs -> LumaCore.Person in
            var joints: [LumaCore.Joint: LumaCore.Keypoint] = [:]
            if let pts = try? obs.recognizedPoints(.all) {
                for (name, p) in pts {
                    guard let j = Self.joints[name] else { continue }
                    joints[j] = LumaCore.Keypoint(NPoint(Double(p.location.x), 1 - Double(p.location.y)), Double(p.confidence))
                }
            }
            var person = LumaCore.Person(joints: joints)
            // Attach the face whose box contains the nose (or the nearest one).
            if let nose = person.j(.nose) {
                person.face = faceInfos.min { $0.box.center.distance(to: nose) < $1.box.center.distance(to: nose) }
            }
            return person
        }

        var spatial = SpatialInput()
        let personBoxes = people.compactMap { (p: LumaCore.Person) -> NRect? in p.box }
        spatial.subject = personBoxes.isEmpty ? subject.salient : personBoxes.reduce(NRect.zero) { $0.union($1) }
        spatial.faces = subject.faces
        spatial.salientRegions = salient
        if let h = horizon.results?.first {
            spatial.horizonTilt = Double(h.angle) * 180 / .pi
            spatial.horizonConfidence = Double(h.confidence)
        }
        spatial.grid = lumaGrid(buffer)
        if let main = faceInfos.max(by: { $0.box.area < $1.box.area }), let yaw = main.yaw {
            spatial.facing = max(-1, min(1, yaw / 45))
        }

        let evidence = SceneEvidence(model: scene.probabilities(), labels: Array(labels),
                                     photometry: photometry, subject: subject)
        return FrameAnalysis(evidence: evidence, people: people, spatial: spatial)
    }

    /// Explicit mapping: Vision's raw keys are not plain names ("left_shoulder_1_joint", …).
    private static let joints: [VNHumanBodyPoseObservation.JointName: LumaCore.Joint] = [
        .nose: .nose, .leftEye: .leftEye, .rightEye: .rightEye, .leftEar: .leftEar, .rightEar: .rightEar,
        .neck: .neck, .leftShoulder: .leftShoulder, .rightShoulder: .rightShoulder,
        .leftElbow: .leftElbow, .rightElbow: .rightElbow, .leftWrist: .leftWrist, .rightWrist: .rightWrist,
        .root: .root, .leftHip: .leftHip, .rightHip: .rightHip,
        .leftKnee: .leftKnee, .rightKnee: .rightKnee, .leftAnkle: .leftAnkle, .rightAnkle: .rightAnkle,
    ]

    /// Vision boxes are bottom-left origin; LumaCore uses top-left.
    private func topLeft(_ r: CGRect) -> NRect {
        NRect(x: Double(r.minX), y: Double(1 - r.maxY), width: Double(r.width), height: Double(r.height))
    }

    /// 8×8 mean luma from the Y plane (works for 420 8- and 10-bit buffers).
    private func lumaGrid(_ buffer: CVPixelBuffer, size: Int = 8) -> LumaGrid? {
        guard CVPixelBufferIsPlanar(buffer) else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(buffer, 0), h = CVPixelBufferGetHeightOfPlane(buffer, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let format = CVPixelBufferGetPixelFormatType(buffer)
        let tenBit = format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let videoRange = format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            || format == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        var sums = [Double](repeating: 0, count: size * size), counts = sums
        let step = 8
        for y in Swift.stride(from: 0, to: h, by: step) {
            let row = base.advanced(by: y * stride)
            let gy = min(size - 1, y * size / h)
            for x in Swift.stride(from: 0, to: w, by: step) {
                var v: Double
                if tenBit {
                    v = Double(row.load(fromByteOffset: x * 2, as: UInt16.self) >> 6) / 1023
                } else {
                    v = Double(row.load(fromByteOffset: x, as: UInt8.self)) / 255
                }
                if videoRange { v = (v - 16.0 / 255) / (219.0 / 255) }
                let i = gy * size + min(size - 1, x * size / w)
                sums[i] += min(max(v, 0), 1); counts[i] += 1
            }
        }
        return LumaGrid(columns: size, rows: size, values: zip(sums, counts).map { $1 > 0 ? $0 / $1 : 0 })
    }
}

extension Photometry {
    /// Adapter from the app's existing C photometry struct (`LMLight`, filled by
    /// `lmScore`). Field meanings inferred from 0.12's names; check against the C source.
    init(light l: LMLight) {
        self.init()
        meanLuma = Double(l.mean)
        skyFraction = Double(l.sky)
        horizonConfidence = Double(l.horizonConfidence)
        golden = Double(l.golden)
        snow = Double(l.snow)
        foliage = Double(l.foliage)
        mirror = Double(l.mirror)
        haze = Double(l.haze)
        backlit = l.backlit != 0
        isDark = l.dark != 0
        // Approximation: 0.12 has no neon-pixel measure. Prefer adding one to lmScore
        // (share of bright pixels with saturation > 0.6) and mapping it here.
        saturatedHighlights = Double(l.clipped)
    }
}
