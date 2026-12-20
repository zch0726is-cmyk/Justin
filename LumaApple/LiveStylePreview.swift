// iOS only. Real-time style preview in the main viewfinder.
//
// 0.12 showed the viewfinder by publishing a CGImage per frame
// (`Finder._frame: Published<CGImage?>`), and the look was only visible after
// capture. This view renders every camera buffer through the *same* 3D LUT the
// developer uses (StyleRecipe.cube), on the GPU, with EDR so HDR highlights in
// the viewfinder are not clipped. Hold-to-compare shows the original on the left.
import MetalKit
import SwiftUI
import CoreImage
import CoreImage.CIFilterBuiltins
import AVFoundation
import LumaCore

final class LiveStyleRenderer: NSObject, MTKViewDelegate, @unchecked Sendable {
    let device: MTLDevice
    private let queue: MTLCommandQueue
    private let context: CIContext
    private let p3 = CGColorSpace(name: CGColorSpace.displayP3)!
    private let outputSpace = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!

    private let lock = NSLock()
    private var latest: CIImage?
    private var cubeFilter = CIFilter.colorCubeWithColorSpace()
    private var recipe: StyleRecipe?
    /// 0 = full style, 1 = original on the whole frame; values in between = split position.
    private var split: CGFloat = 0

    init?(device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        guard let device, let queue = device.makeCommandQueue() else { return nil }
        self.device = device
        self.queue = queue
        context = CIContext(mtlCommandQueue: queue, options: [
            .workingColorSpace: CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3)!,
            .workingFormat: CIFormat.RGBAh,
            .cacheIntermediates: false,
            .name: "LumaLivePreview",
        ])
        super.init()
        cubeFilter.cubeDimension = 33
        cubeFilter.colorSpace = p3
    }

    /// Called from the video data output queue for every frame.
    func enqueue(_ buffer: CVPixelBuffer) {
        let image = CIImage(cvPixelBuffer: buffer)
        lock.lock(); latest = image; lock.unlock()
    }

    /// Update the look (from Plan.style + the user's ColourTune).
    /// Call off the main thread: building the 33³ cube takes a few milliseconds.
    func setRecipe(_ r: StyleRecipe) {
        lock.lock(); let same = r == recipe; lock.unlock()
        guard !same else { return }
        let data = r.cubeData(dimension: 33)               // ≈ 0.6 MB
        lock.lock(); recipe = r; cubeFilter.cubeData = data; lock.unlock()
    }

    func setCompare(_ fraction: CGFloat) {
        lock.lock(); split = max(0, min(1, fraction)); lock.unlock()
    }

    func configure(_ view: MTKView) {
        view.device = device
        view.delegate = self
        view.framebufferOnly = false               // CoreImage writes into the drawable
        view.colorPixelFormat = .rgba16Float       // EDR-capable
        view.preferredFramesPerSecond = 30
        view.autoResizeDrawable = true
        if let layer = view.layer as? CAMetalLayer {
            layer.wantsExtendedDynamicRangeContent = true
            layer.colorspace = outputSpace
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        lock.lock()
        let frame = latest
        let styled: CIImage? = {
            guard let frame, recipe != nil else { return frame }
            cubeFilter.inputImage = frame
            return cubeFilter.outputImage
        }()
        let splitAt = split
        lock.unlock()

        guard let frame, let styled, let drawable = view.currentDrawable,
              let buffer = queue.makeCommandBuffer() else { return }

        // Aspect-fill the frame into the drawable (connection already rotates buffers to portrait).
        let target = CGRect(origin: .zero, size: view.drawableSize)
        let scale = max(target.width / frame.extent.width, target.height / frame.extent.height)
        let fitted = { (img: CIImage) -> CIImage in
            let t = img.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            return t.transformed(by: CGAffineTransform(translationX: (target.width - t.extent.width) / 2 - t.extent.minX,
                                                       y: (target.height - t.extent.height) / 2 - t.extent.minY))
        }
        var output = fitted(styled)
        if splitAt > 0 {
            let cut = target.width * splitAt
            let original = fitted(frame).cropped(to: CGRect(x: 0, y: 0, width: cut, height: target.height))
            output = original.composited(over: output)
        }

        let destination = CIRenderDestination(width: Int(target.width), height: Int(target.height),
                                              pixelFormat: view.colorPixelFormat, commandBuffer: buffer,
                                              mtlTextureProvider: { drawable.texture })
        destination.colorSpace = outputSpace
        _ = try? context.startTask(toRender: output.cropped(to: target), to: destination)
        buffer.present(drawable)
        buffer.commit()
    }
}

/// SwiftUI wrapper: replaces the CGImage-based `Feed` view in CameraScreen.
struct LiveStyleView: UIViewRepresentable {
    let renderer: LiveStyleRenderer

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: renderer.device)
        renderer.configure(view)
        view.contentMode = .scaleAspectFill
        view.isOpaque = true
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {}
}
