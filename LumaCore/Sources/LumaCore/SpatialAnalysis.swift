import Foundation

/// Coarse luminance map of the frame (row-major, top row first), values 0...1.
public struct LumaGrid: Equatable, Sendable {
    public let columns: Int
    public let rows: Int
    public let values: [Double]

    public init(columns: Int, rows: Int, values: [Double]) {
        precondition(values.count == columns * rows, "grid size mismatch")
        self.columns = columns; self.rows = rows; self.values = values
    }

    public func value(col: Int, row: Int) -> Double { values[row * columns + col] }

    /// Mean luminance inside a normalized rect (cells weighted by overlap).
    public func mean(in r: NRect) -> Double? {
        let rect = r.clamped
        guard !rect.isEmpty else { return nil }
        var sum = 0.0, wsum = 0.0
        let cw = 1.0 / Double(columns), ch = 1.0 / Double(rows)
        for row in 0..<rows {
            for col in 0..<columns {
                let cell = NRect(x: Double(col) * cw, y: Double(row) * ch, width: cw, height: ch)
                let w = cell.intersection(rect).area
                if w > 0 { sum += w * value(col: col, row: row); wsum += w }
            }
        }
        return wsum > 0 ? sum / wsum : nil
    }

    public var mean: Double { values.reduce(0, +) / Double(max(values.count, 1)) }
}

public enum LightDirection: String, Sendable, Equatable {
    case front, left, right, back, flat
}

/// Inputs for the joint subject / background / light / space analysis.
public struct SpatialInput: Sendable {
    public var subject: NRect?             // main subject (person union, salient object, …)
    public var faces: [NRect] = []
    public var salientRegions: [NRect] = []
    public var horizonY: Double?           // where the horizon crosses the centre, 0 top … 1 bottom
    public var horizonTilt: Double = 0     // degrees, + = clockwise
    public var horizonConfidence: Double = 0
    public var grid: LumaGrid?
    /// Mean relative depth (0 near … 1 far) of subject and background, if depth/disparity exists.
    public var subjectDepth: Double?
    public var backgroundDepth: Double?
    /// Direction the subject faces in the image (-1 left … +1 right), e.g. from face yaw.
    public var facing: Double = 0
    public init() {}
}

/// Result of the joint analysis; consumed by composition advice, pose advice,
/// crop selection and the aesthetic fusion.
public struct SpatialContext: Equatable, Sendable {
    public var subject: NRect?
    /// Offset from subject centre to the nearest third-line intersection.
    public var thirdsOffset: NPoint = NPoint(0, 0)
    public var subjectScale: Double = 0                 // subject area / frame
    public var headroom: Double?                        // gap above the highest face, 0...1
    public var leadRoom: Double = 0                     // space in front of the subject's facing direction
    public var horizonOnThird: Bool = false
    public var horizonTilt: Double = 0
    public var light: LightDirection = .flat
    public var subjectToBackgroundContrast: Double = 0  // luminance ratio, log2
    public var depthSeparation: Double?                 // background depth − subject depth
    public var edgeClutter: Double = 0                  // salient mass touching frame edges, 0...1
    public var balance: Double = 0                      // left/right visual weight balance, −1...1
}

public enum SpatialAnalyzer {
    public static func analyze(_ i: SpatialInput) -> SpatialContext {
        var c = SpatialContext()
        c.subject = i.subject
        c.horizonTilt = i.horizonTilt

        if let s = i.subject {
            c.subjectScale = s.area
            let thirds = [NPoint(1.0/3, 1.0/3), NPoint(2.0/3, 1.0/3), NPoint(1.0/3, 2.0/3), NPoint(2.0/3, 2.0/3)]
            let anchor = faceOrCentre(subject: s, faces: i.faces)
            let nearest = thirds.min { $0.distance(to: anchor) < $1.distance(to: anchor) }!
            c.thirdsOffset = nearest - anchor
            if i.facing > 0.2 { c.leadRoom = 1 - s.maxX }
            else if i.facing < -0.2 { c.leadRoom = s.minX }
            else { c.leadRoom = min(s.minX, 1 - s.maxX) }
        }
        if let top = i.faces.map(\.minY).min() { c.headroom = top }

        if let h = i.horizonY, i.horizonConfidence > 0.4 {
            c.horizonOnThird = abs(h - 1.0/3) < 0.06 || abs(h - 2.0/3) < 0.06
        }

        if let g = i.grid {
            c.light = lightDirection(grid: g, subject: i.subject, faces: i.faces)
            if let s = i.subject, let inside = g.mean(in: s) {
                let bg = backgroundMean(grid: g, excluding: s)
                c.subjectToBackgroundContrast = log2(max(inside, 0.01) / max(bg, 0.01))
            }
            c.balance = horizontalBalance(g)
        }
        if let sd = i.subjectDepth, let bd = i.backgroundDepth { c.depthSeparation = bd - sd }
        c.edgeClutter = edgeClutter(i.salientRegions, subject: i.subject)
        return c
    }

    static func faceOrCentre(subject: NRect, faces: [NRect]) -> NPoint {
        // For people, the eyes are what should sit on a third line.
        if let f = faces.filter({ subject.intersection($0).area > 0 }).max(by: { $0.area < $1.area }) {
            return NPoint(f.midX, f.minY + f.height * 0.4)
        }
        return subject.center
    }

    static func backgroundMean(grid g: LumaGrid, excluding s: NRect) -> Double {
        var sum = 0.0, wsum = 0.0
        let cw = 1.0 / Double(g.columns), ch = 1.0 / Double(g.rows)
        for row in 0..<g.rows {
            for col in 0..<g.columns {
                let cell = NRect(x: Double(col) * cw, y: Double(row) * ch, width: cw, height: ch)
                let w = cell.area - cell.intersection(s).area
                if w > 0 { sum += w * g.value(col: col, row: row); wsum += w }
            }
        }
        return wsum > 0 ? sum / wsum : g.mean
    }

    /// Light direction relative to the subject: compares the two halves of the
    /// main face (or subject), and subject vs background brightness.
    static func lightDirection(grid g: LumaGrid, subject: NRect?, faces: [NRect]) -> LightDirection {
        guard let target = faces.max(by: { $0.area < $1.area }) ?? subject else { return .flat }
        let left = NRect(x: target.minX, y: target.minY, width: target.width / 2, height: target.height)
        let right = NRect(x: target.midX, y: target.minY, width: target.width / 2, height: target.height)
        guard let l = g.mean(in: left), let r = g.mean(in: right), let inside = g.mean(in: target) else { return .flat }
        let bg = backgroundMean(grid: g, excluding: target)
        if bg > inside * 1.8 && bg > 0.35 { return .back }
        let side = log2(max(l, 0.01) / max(r, 0.01))
        if side > 0.35 { return .left }     // left half brighter: light from image-left
        if side < -0.35 { return .right }
        return inside > bg * 1.15 ? .front : .flat
    }

    static func horizontalBalance(_ g: LumaGrid) -> Double {
        // Visual weight ≈ deviation from mid-grey, by column.
        var left = 0.0, right = 0.0
        for row in 0..<g.rows {
            for col in 0..<g.columns {
                let w = abs(g.value(col: col, row: row) - 0.45)
                let x = (Double(col) + 0.5) / Double(g.columns)
                if x < 0.5 { left += w * (0.5 - x) } else { right += w * (x - 0.5) }
            }
        }
        let t = left + right
        return t > 0 ? (right - left) / t : 0
    }

    static func edgeClutter(_ regions: [NRect], subject: NRect?) -> Double {
        let edge = 0.04
        var mass = 0.0
        for r in regions {
            if let s = subject, r.iou(s) > 0.3 { continue }
            let touches = r.minX < edge || r.minY < edge || r.maxX > 1 - edge || r.maxY > 1 - edge
            if touches { mass += r.area }
        }
        return clamp(mass * 4, 0, 1)
    }
}
