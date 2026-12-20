// iOS 18+ (app targets iOS 26). Renders the styled photo while keeping:
//  • original resolution — no resampling; crops are integer pixel rects of the
//    full-resolution image and only if CropSelector accepted them;
//  • HDR — the HEIF gain map is read with `.expandToHDR` and a new gain map is
//    written for the styled result (`.hdrImage`), so highlights stay bright on
//    HDR displays;
//  • colour — float16 linear Display P3 working space, 10-bit HEIF in P3 out;
//  • metadata — EXIF/GPS/TIFF/MakerApple are carried over, orientation baked in.
import CoreImage
import CoreImage.CIFilterBuiltins
import ImageIO
import LumaCore

@available(iOS 18.0, *)
final class HighFidelityDeveloper: @unchecked Sendable {
    private let context: CIContext
    private let p3 = CGColorSpace(name: CGColorSpace.displayP3)!
    private var cubeCache: (StyleRecipe, Data)?

    init() {
        context = CIContext(options: [
            .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!,
            .workingFormat: CIFormat.RGBAh,          // float16: no banding, keeps >1.0 values
            .cacheIntermediates: false,              // 48 MP intermediates are large
        ])
    }

    struct Output {
        var heif: Data          // styled, P3 10-bit, with gain map when the source had HDR
        var original: Data      // the untouched camera file (also saved, as in 0.12)
    }

    /// - Parameters:
    ///   - data: `AVCapturePhoto.fileDataRepresentation()` (HEIF from HighFidelityCapture).
    ///   - recipe: the same recipe the live preview used.
    ///   - crop: normalized crop chosen by `CropSelector` (`NRect.unit` = keep everything).
    func develop(_ data: Data, recipe: StyleRecipe, crop: NRect) throws -> Output {
        guard let sdr = CIImage(data: data, options: [.applyOrientationProperty: true]) else {
            throw DevelopError.unreadable
        }
        // HDR version of the same photo (nil if the file has no gain map).
        let hdr = CIImage(data: data, options: [.applyOrientationProperty: true, .expandToHDR: true])
        let hasHDR = hdr.map { $0.contentHeadroom > 1.01 } ?? false

        let rect = pixelRect(crop, in: sdr.extent)
        let styledSDR = style(sdr.cropped(to: rect), recipe: recipe)
            .transformed(by: CGAffineTransform(translationX: -rect.minX, y: -rect.minY))

        var props = sdr.properties
        props[kCGImagePropertyOrientation as String] = 1          // orientation already applied
        props[kCGImagePropertyPixelWidth as String] = Int(rect.width)
        props[kCGImagePropertyPixelHeight as String] = Int(rect.height)
        if var exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            exif[kCGImagePropertyExifPixelXDimension as String] = Int(rect.width)
            exif[kCGImagePropertyExifPixelYDimension as String] = Int(rect.height)
            props[kCGImagePropertyExifDictionary as String] = exif
        }
        let base = styledSDR.settingProperties(props)

        var options: [CIImageRepresentationOption: Any] = [:]
        if hasHDR, let hdr, let kernel = Self.hdrKernel {
            // Re-apply the original per-pixel HDR boost to the styled image:
            // styledHDR = styledSDR × clamp(HDR / SDR, 1, headroom). Done in an
            // explicit Metal kernel (LumaKernels.ci.metal) so there is no
            // ambiguity about blend-mode operand order or alpha handling.
            let shift = CGAffineTransform(translationX: -rect.minX, y: -rect.minY)
            let h = hdr.cropped(to: rect).transformed(by: shift)
            let s = sdr.cropped(to: rect).transformed(by: shift)
            if let styledHDR = kernel.apply(extent: styledSDR.extent,
                                            arguments: [h, s, styledSDR, Float(hdr.contentHeadroom)]) {
                options[.hdrImage] = styledHDR
            }
        }
        let heif = try context.heif10Representation(of: base, colorSpace: p3, options: options)
        return Output(heif: heif, original: data)
    }

    /// Applies the recipe to the SDR range with the exact LUT the preview uses.
    func style(_ image: CIImage, recipe: StyleRecipe) -> CIImage {
        let cube: Data
        if let c = cubeCache, c.0 == recipe { cube = c.1 } else {
            cube = recipe.cubeData(dimension: 33); cubeCache = (recipe, cube)
        }
        let f = CIFilter.colorCubeWithColorSpace()
        f.inputImage = image
        f.cubeDimension = 33
        f.cubeData = cube
        f.colorSpace = p3                         // LUT is defined on gamma-encoded P3
        f.extrapolate = false
        return f.outputImage ?? image
    }

    /// Normalized top-left crop → integer pixel rect in CoreImage's bottom-left space.
    func pixelRect(_ crop: NRect, in extent: CGRect) -> CGRect {
        let c = crop.clamped
        guard c != .unit, !c.isEmpty else { return extent.integral }
        let w = (Double(extent.width) * c.width).rounded(.down)
        let h = (Double(extent.height) * c.height).rounded(.down)
        let x = (Double(extent.minX) + Double(extent.width) * c.x).rounded(.down)
        let yTop = Double(extent.height) * c.y
        let y = (Double(extent.minY) + Double(extent.height) - yTop - h).rounded(.down)
        return CGRect(x: x, y: y, width: w, height: h)
    }

    /// Compiled from LumaKernels.ci.metal (needs the `-fcikernel` build rule, see docs).
    static let hdrKernel: CIColorKernel? = {
        guard let url = Bundle.main.url(forResource: "LumaKernels", withExtension: "ci.metallib"),
              let data = try? Data(contentsOf: url) else { return nil }
        return try? CIColorKernel(functionName: "lumaHDRStyle", fromMetalLibraryData: data)
    }()

    enum DevelopError: Error { case unreadable }
}
