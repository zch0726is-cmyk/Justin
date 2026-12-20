// iOS only. Runs the trained scene model (training/scene → LumaScene.mlpackage)
// and maps its classes to LumaCore.SceneKind.
import CoreML
import Vision
import LumaCore

final class SceneModelRunner: @unchecked Sendable {
    private let request: VNCoreMLRequest?

    /// Loads `LumaScene.mlmodelc` from the app bundle. If the model is missing the
    /// runner returns nil predictions and SceneFusion falls back to Vision + rules.
    init(bundle: Bundle = .main) {
        guard let url = bundle.url(forResource: "LumaScene", withExtension: "mlmodelc") else {
            request = nil; return
        }
        do {
            let config = MLModelConfiguration()
            config.computeUnits = .all            // Neural Engine when available
            let model = try VNCoreMLModel(for: MLModel(contentsOf: url, configuration: config))
            let r = VNCoreMLRequest(model: model)
            // The model was trained on centre crops of the full frame.
            r.imageCropAndScaleOption = .centerCrop
            request = r
        } catch {
            request = nil
        }
    }

    var isAvailable: Bool { request != nil }

    /// Request to add to the frame's `VNImageRequestHandler.perform` batch.
    var visionRequest: VNRequest? { request }

    /// Reads the probabilities after `perform`. Class labels in the model are the
    /// `SceneKind` raw values (see training/scene/taxonomy.yaml).
    func probabilities() -> [SceneKind: Double]? {
        guard let results = request?.results as? [VNClassificationObservation], !results.isEmpty else { return nil }
        var out: [SceneKind: Double] = [:]
        for r in results {
            if let k = SceneKind(rawValue: r.identifier) { out[k] = Double(r.confidence) }
        }
        return out.isEmpty ? nil : out
    }
}

/// Runs the trained aesthetic model (training/aesthetic → LumaAesthetic.mlpackage).
/// Outputs: `score` (expected score, 1...10) and `preference` (Bradley–Terry logit).
final class AestheticModelRunner: @unchecked Sendable {
    private let model: VNCoreMLModel?

    init(bundle: Bundle = .main) {
        guard let url = bundle.url(forResource: "LumaAesthetic", withExtension: "mlmodelc"),
              let ml = try? MLModel(contentsOf: url, configuration: MLModelConfiguration()),
              let vn = try? VNCoreMLModel(for: ml) else { model = nil; return }
        model = vn
    }

    /// Scores one image (call on a background queue; ~10–20 ms on A17-class NE).
    func score(cgImage: CGImage, orientation: CGImagePropertyOrientation) -> (score: Double, preference: Double)? {
        guard let model else { return nil }
        let request = VNCoreMLRequest(model: model)
        request.imageCropAndScaleOption = .scaleFit    // whole frame, letterboxed as in training
        let handler = VNImageRequestHandler(cgImage: cgImage, orientation: orientation)
        guard (try? handler.perform([request])) != nil,
              let obs = request.results as? [VNCoreMLFeatureValueObservation] else { return nil }
        var score: Double?, pref: Double?
        for o in obs {
            guard let arr = o.featureValue.multiArrayValue, arr.count > 0 else { continue }
            switch o.featureName {
            case "score": score = arr[0].doubleValue
            case "preference": pref = arr[0].doubleValue
            default: break
            }
        }
        guard let s = score else { return nil }
        return ((s - 1) / 9, pref ?? 0)   // normalise 1...10 → 0...1
    }
}
