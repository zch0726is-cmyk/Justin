// iOS only. Capture configuration that keeps full resolution, HDR and wide colour.
//
// What 0.12 did (from the binary): processed photos were requested as
// `AVVideoCodecType.jpeg`, rendered through a CIContext whose working space was
// sRGB, converted with `createCGImage(format: kCIFormatRGBA8, colorSpace: sRGB)`
// and re-encoded as JPEG with CGImageDestination. That drops the HDR gain map,
// clips Display P3 to sRGB, quantises to 8 bits and then crops to the AI frame.
import AVFoundation

enum HighFidelityCapture {
    /// Session-level setup for photo mode. Call inside begin/commitConfiguration.
    static func configure(session: AVCaptureSession, device: AVCaptureDevice,
                          photo: AVCapturePhotoOutput, video: AVCaptureVideoDataOutput) throws {
        // `.photo` keeps the full-resolution photo formats; `.high` (also used by
        // 0.12) is a video preset and can cap photo dimensions on some devices.
        if session.canSetSessionPreset(.photo) { session.sessionPreset = .photo }
        // Let AVFoundation pick P3 where the format supports it.
        session.automaticallyConfiguresCaptureDeviceForWideColor = true

        try device.lockForConfiguration()
        defer { device.unlockForConfiguration() }
        if device.activeFormat.supportedColorSpaces.contains(.P3_D65) {
            device.activeColorSpace = .P3_D65
        }
        if device.activeFormat.isVideoHDRSupported {
            device.automaticallyAdjustsVideoHDREnabled = true   // HDR viewfinder frames
        }

        photo.maxPhotoQualityPrioritization = .quality
        if let biggest = device.activeFormat.supportedMaxPhotoDimensions
            .max(by: { Int($0.width) * Int($0.height) < Int($1.width) * Int($1.height) }) {
            photo.maxPhotoDimensions = biggest                // e.g. 8064×6048 on 48 MP sensors
        }

        // Viewfinder buffers: 10-bit when HDR video is available, so the live
        // preview can show EDR highlights; 8-bit 420 otherwise. Both are read by
        // Vision and CoreImage without conversion.
        let tenBit = kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        let eightBit = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        let available = video.availableVideoPixelFormatTypes
        let format = (device.activeFormat.isVideoHDRSupported && available.contains(tenBit)) ? tenBit : eightBit
        video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: format]
        video.alwaysDiscardsLateVideoFrames = true
    }

    /// Per-shot settings for a processed (non-RAW) photo.
    static func settings(for photo: AVCapturePhotoOutput, flash: AVCaptureDevice.FlashMode,
                         fast: Bool) -> AVCapturePhotoSettings {
        // HEVC/HEIF carries 10-bit data and the HDR gain map; JPEG (0.12) does not.
        let settings: AVCapturePhotoSettings
        if photo.availablePhotoCodecTypes.contains(.hevc) {
            settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.hevc])
        } else {
            settings = AVCapturePhotoSettings()
        }
        settings.maxPhotoDimensions = photo.maxPhotoDimensions
        // Only drop to .balanced for fast action; never .speed (it lowers resolution
        // and fusion quality on several devices).
        settings.photoQualityPrioritization = fast ? .balanced : photo.maxPhotoQualityPrioritization
        if photo.supportedFlashModes.contains(flash) { settings.flashMode = flash }
        if photo.isDepthDataDeliveryEnabled { settings.isDepthDataDeliveryEnabled = true }
        if photo.isPortraitEffectsMatteDeliveryEnabled { settings.isPortraitEffectsMatteDeliveryEnabled = true }
        return settings
    }
}
