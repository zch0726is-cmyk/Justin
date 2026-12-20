// iOS only. Runs the on-device models from training/hf:
//   LumaVision.mlmodelc  one CLIP ViT-B/32 pass -> scene, aesthetic, composition,
//                        lighting, portrait (layout: training/hf/export_vision.py)
//   LumaDepth.mlmodelc   Depth Anything V2 Small -> relative disparity
// The 0.12.1 IPA uses the same models from LumaFix (ipa-patch/LumaFix/LumaModels.m).
import CoreImage
import CoreML
import Vision
import LumaCore

/// All LumaVision outputs of one pass. "z" values are standard scores against
/// each head's training labels (0 = dataset average, +1 = one SD better).
struct VisionHeads: Sendable {
    var scene: [SceneKind: Double]
    var aestheticScore: Double        // AVA mean opinion, 1...10
    var aestheticPreference: Double   // Bradley–Terry log-odds
    var aestheticZ: Double
    var cropZ: Double                 // GAIC crop composition
    var compositionZ: [String: Double] // AADB: overall, thirds, balance, symmetry, repetition, object, dof
    var lightingZ: [String: Double]   // AADB light, SPAQ mos/brightness/colourfulness/contrast/noise/sharpness, KonIQ
    var lightCondition: [String: Double] // night, golden, sunny, overcast, artificial, daylight
    var portraitZ: Double
    var eyesOpen: Double              // meaningful on a face crop

    /// The fused still score LumaFix gives the 0.12 app, without Apple's part
    /// (same formula as luma_fused_z in ipa-patch/LumaFix/LumaPolicy.c).
    var fusedZ: Double {
        let zA = aestheticZ
        let zC = 0.6 * cropZ + 0.4 * (compositionZ["overall"] ?? 0)
        // At night sharpness decides more pictures than anything else.
        let night = min(max(lightCondition["night"] ?? 0, 0), 1)
        let light = lightingZ["light"] ?? 0, mos = lightingZ["spaqMOS"] ?? 0, koniq = lightingZ["koniq"] ?? 0
        let day = 0.4 * light + 0.3 * mos + 0.3 * koniq
        let dark = 0.3 * light + 0.2 * mos + 0.2 * koniq + 0.3 * (lightingZ["sharpness"] ?? 0)
        let zL = (1 - night) * day + night * dark
        // People: a continuous blend, so two crops of one photo never switch formulas.
        let people = min(max((scene[.portrait] ?? 0) + (scene[.group] ?? 0), 0), 1)
        let p = min(max((people - 0.3) / 0.4, 0), 1)
        let zP = 0.8 * portraitZ + 0.2 * (compositionZ["dof"] ?? 0)
        let without = 0.40 * zA + 0.35 * zC + 0.25 * zL
        let with = 0.30 * zA + 0.25 * zC + 0.20 * zL + 0.25 * zP
        return min(max((1 - p) * without + p * with, -4), 4)
    }
}

private func loadVision(_ bundle: Bundle) -> VNCoreMLModel? {
    guard let url = bundle.url(forResource: "LumaVision", withExtension: "mlmodelc") else { return nil }
    let config = MLModelConfiguration()
    config.computeUnits = .all            // Neural Engine when available
    return try? VNCoreMLModel(for: MLModel(contentsOf: url, configuration: config))
}

private func floats(_ obs: [VNCoreMLFeatureValueObservation], _ name: String, _ n: Int) -> [Double]? {
    guard let a = obs.first(where: { $0.featureName == name })?.featureValue.multiArrayValue, a.count >= n else {
        return nil
    }
    return (0..<n).map { a[$0].doubleValue }
}

private func parseHeads(_ results: [VNObservation]?) -> VisionHeads? {
    guard let obs = results as? [VNCoreMLFeatureValueObservation],
          let s = floats(obs, "scene", SceneKind.allCases.count),
          let a = floats(obs, "aesthetic", 3), let c = floats(obs, "composition", 8),
          let l = floats(obs, "lighting", 14), let p = floats(obs, "portrait", 2) else { return nil }
    var scene: [SceneKind: Double] = [:]
    for (k, v) in zip(SceneKind.allCases, s) { scene[k] = v }   // same order as SCENE_CLASSES
    let compNames = ["overall", "thirds", "balance", "symmetry", "repetition", "object", "dof"]
    let lightNames = ["light", "spaqMOS", "brightness", "colourfulness", "contrast", "noise", "sharpness", "koniq"]
    let condNames = ["night", "golden", "sunny", "overcast", "artificial", "daylight"]
    return VisionHeads(
        scene: scene, aestheticScore: a[0], aestheticPreference: a[1], aestheticZ: a[2], cropZ: c[0],
        compositionZ: Dictionary(uniqueKeysWithValues: zip(compNames, c.dropFirst())),
        lightingZ: Dictionary(uniqueKeysWithValues: zip(lightNames, l.prefix(8))),
        lightCondition: Dictionary(uniqueKeysWithValues: zip(condNames, l.dropFirst(8))),
        portraitZ: p[0], eyesOpen: p[1])
}

/// Scene probabilities for SceneFusion, from the LumaVision scene head.
final class SceneModelRunner: @unchecked Sendable {
    private let request: VNCoreMLRequest?

    /// If LumaVision is missing the runner returns nil predictions and
    /// SceneFusion falls back to Vision + rules.
    init(bundle: Bundle = .main) {
        guard let model = loadVision(bundle) else { request = nil; return }
        let r = VNCoreMLRequest(model: model)
        r.imageCropAndScaleOption = .scaleFit   // whole frame letterboxed, as in training
        request = r
    }

    var isAvailable: Bool { request != nil }

    /// Request to add to the frame's `VNImageRequestHandler.perform` batch.
    var visionRequest: VNRequest? { request }

    func probabilities() -> [SceneKind: Double]? { heads()?.scene }

    /// Every head of the last pass (scene, aesthetic, composition, lighting, portrait).
    func heads() -> VisionHeads? { parseHeads(request?.results) }
}

/// Still-image scoring with the same model.
final class AestheticModelRunner: @unchecked Sendable {
    private let model: VNCoreMLModel?

    init(bundle: Bundle = .main) { model = loadVision(bundle) }

    /// All heads for one image (background queue; one backbone pass).
    func heads(cgImage: CGImage, orientation: CGImagePropertyOrientation,
               regionOfInterest: CGRect = CGRect(x: 0, y: 0, width: 1, height: 1)) -> VisionHeads? {
        guard let model else { return nil }
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFit
        request.regionOfInterest = regionOfInterest
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation)
        guard (try? handler.perform([request])) != nil else { return nil }
        return parseHeads(request.results)
    }

    /// Scores one image: AVA score normalised to 0...1 and the preference logit.
    func score(cgImage: CGImage, orientation: CGImagePropertyOrientation) -> (score: Double, preference: Double)? {
        guard let h = heads(cgImage: cgImage, orientation: orientation) else { return nil }
        return ((h.aestheticScore - 1) / 9, h.aestheticPreference)
    }
}

/// Relative disparity (nearest = 1, far = 0) for photos without camera depth.
final class DepthEstimator: @unchecked Sendable {
    static let width = 518, height = 392
    private let model: MLModel?
    private let context = CIContext(options: [.workingColorSpace: CGColorSpace(name: CGColorSpace.sRGB)!])

    init(bundle: Bundle = .main) {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        model = bundle.url(forResource: "LumaDepth", withExtension: "mlmodelc")
            .flatMap { try? MLModel(contentsOf: $0, configuration: config) }
    }

    var isAvailable: Bool { model != nil }

    /// Disparity at the model's resolution, oriented like `image`, origin at zero.
    func disparity(for image: CIImage) -> CIImage? {
        guard let model, !image.extent.isEmpty, !image.extent.isInfinite else { return nil }
        let portrait = image.extent.height > image.extent.width
        var input = image.transformed(by: .init(translationX: -image.extent.minX, y: -image.extent.minY))
        if portrait { input = input.oriented(.right) }
        input = input.transformed(by: .init(translationX: -input.extent.minX, y: -input.extent.minY))
        input = input.transformed(by: .init(scaleX: CGFloat(Self.width) / input.extent.width,
                                            y: CGFloat(Self.height) / input.extent.height))
        var rgb: CVPixelBuffer?
        CVPixelBufferCreate(nil, Self.width, Self.height, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &rgb)
        guard let rgb else { return nil }
        context.render(input, to: rgb, bounds: CGRect(x: 0, y: 0, width: Self.width, height: Self.height),
                       colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        guard let fp = try? MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: rgb)]),
              let out = try? model.prediction(from: fp),
              let d = out.featureValue(for: "disparity")?.multiArrayValue,
              d.count >= Self.width * Self.height else { return nil }
        var disp: CVPixelBuffer?
        CVPixelBufferCreate(nil, Self.width, Self.height, kCVPixelFormatType_DisparityFloat32,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &disp)
        guard let disp else { return nil }
        CVPixelBufferLockBaseAddress(disp, [])
        let base = CVPixelBufferGetBaseAddress(disp)!
        let stride = CVPixelBufferGetBytesPerRow(disp)
        for y in 0..<Self.height {
            let row = (base + y * stride).assumingMemoryBound(to: Float.self)
            // The Int subscript is a logical (row-major) index; MLMultiArray applies its own strides.
            for x in 0..<Self.width { row[x] = d[y * Self.width + x].floatValue }
        }
        CVPixelBufferUnlockBaseAddress(disp, [])
        var map = CIImage(cvPixelBuffer: disp)
        if portrait { map = map.oriented(.left) }
        return map.transformed(by: .init(translationX: -map.extent.minX, y: -map.extent.minY))
    }
}
