import Foundation

/// Point in normalized image coordinates: origin top-left, x right, y down, 0...1.
public struct NPoint: Equatable, Hashable, Sendable, Codable {
    public var x: Double
    public var y: Double
    public init(_ x: Double, _ y: Double) { self.x = x; self.y = y }

    public static func - (a: NPoint, b: NPoint) -> NPoint { NPoint(a.x - b.x, a.y - b.y) }
    public static func + (a: NPoint, b: NPoint) -> NPoint { NPoint(a.x + b.x, a.y + b.y) }
    public func distance(to p: NPoint) -> Double { hypot(x - p.x, y - p.y) }
    public static func mid(_ a: NPoint, _ b: NPoint) -> NPoint { NPoint((a.x + b.x) / 2, (a.y + b.y) / 2) }
}

/// Rectangle in normalized image coordinates (top-left origin).
public struct NRect: Equatable, Hashable, Sendable, Codable {
    public var x: Double
    public var y: Double
    public var width: Double
    public var height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x; self.y = y; self.width = width; self.height = height
    }

    public static let unit = NRect(x: 0, y: 0, width: 1, height: 1)
    public static let zero = NRect(x: 0, y: 0, width: 0, height: 0)

    public var minX: Double { x }
    public var minY: Double { y }
    public var maxX: Double { x + width }
    public var maxY: Double { y + height }
    public var midX: Double { x + width / 2 }
    public var midY: Double { y + height / 2 }
    public var center: NPoint { NPoint(midX, midY) }
    public var area: Double { max(0, width) * max(0, height) }
    public var isEmpty: Bool { width <= 0 || height <= 0 }

    public func intersection(_ o: NRect) -> NRect {
        let x0 = max(minX, o.minX), y0 = max(minY, o.minY)
        let x1 = min(maxX, o.maxX), y1 = min(maxY, o.maxY)
        guard x1 > x0, y1 > y0 else { return .zero }
        return NRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }

    public func union(_ o: NRect) -> NRect {
        if isEmpty { return o }
        if o.isEmpty { return self }
        let x0 = min(minX, o.minX), y0 = min(minY, o.minY)
        return NRect(x: x0, y: y0, width: max(maxX, o.maxX) - x0, height: max(maxY, o.maxY) - y0)
    }

    public func iou(_ o: NRect) -> Double {
        let i = intersection(o).area
        let u = area + o.area - i
        return u > 0 ? i / u : 0
    }

    public func contains(_ p: NPoint) -> Bool { p.x >= minX && p.x <= maxX && p.y >= minY && p.y <= maxY }

    /// Clamp into the unit square.
    public var clamped: NRect {
        let x0 = min(max(minX, 0), 1), y0 = min(max(minY, 0), 1)
        let x1 = min(max(maxX, 0), 1), y1 = min(max(maxY, 0), 1)
        return NRect(x: x0, y: y0, width: max(0, x1 - x0), height: max(0, y1 - y0))
    }

    public func insetBy(dx: Double, dy: Double) -> NRect {
        NRect(x: x + dx, y: y + dy, width: width - 2 * dx, height: height - 2 * dy)
    }
}

@inline(__always) func clamp<T: Comparable>(_ v: T, _ lo: T, _ hi: T) -> T { min(max(v, lo), hi) }

/// Smoothstep from edge0 to edge1 (0 below, 1 above).
@inline(__always) func smoothstep(_ e0: Double, _ e1: Double, _ x: Double) -> Double {
    let t = clamp((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)
}

/// Angle (degrees) of the segment a→b relative to horizontal, in -90...90.
func tiltDegrees(_ a: NPoint, _ b: NPoint) -> Double {
    var deg = atan2(b.y - a.y, b.x - a.x) * 180 / .pi
    if deg > 90 { deg -= 180 }
    if deg < -90 { deg += 180 }
    return deg
}
