import Foundation

/// What the viewfinder shows in the hint chip.
public struct HintDisplay: Equatable, Sendable {
    public var text: String
    public var hintID: String?
    /// Small secondary badge (e.g. "保持稳定"), shown next to the hint instead of replacing it.
    public var badge: String?
    /// Position of the current hint in the cyclable list, for "1/3"-style UI.
    public var index: Int
    public var count: Int
}

/// Temporal behaviour for hints.
///
/// Fixes three Luma 0.12 problems in `CameraScreen.displayedHint`:
/// 1. Pose tips were only shown after the user tapped "切换拍摄建议"
///    (state `pose` started at 0 and 0 meant "general hint only").
/// 2. The selection was `poses[pose % (poses.count + 1) - 1]`, so whenever
///    the per-frame pose list changed length the selection jumped to another
///    tip or back to the general hint.
/// 3. Any motion score above 0.54 replaced the whole hint with
///    "动态抓拍，AI 暂不裁切", which is constantly true while people pose.
public struct HintPresenter: Sendable {
    public struct Config: Sendable {
        public var presenceTime: Double = 0.4      // EMA time constant for "is this hint present"
        public var enter: Double = 0.55            // presence needed to become eligible
        public var exit: Double = 0.2              // presence below which it is dropped
        public var minDisplay: Double = 1.6        // keep a tip at least this long
        public var urgentPriorityGap: Int = 15     // a tip this much more important may cut in
        public var deviceMotionLimit: Double = 0.9 // rad/s gyro magnitude that counts as shaking
        public init() {}
    }

    struct Track { var hint: PoseHint; var presence: Double; var eligible: Bool }

    public var config: Config
    private var tracks: [String: Track] = [:]
    private var shownID: String?
    private var shownSince: Double = 0
    private var userSelected: String?
    private var lastTime: Double?
    private var lastComposition = ""

    public init(config: Config = Config()) { self.config = config }

    /// Eligible pose hints in display order.
    public var eligible: [PoseHint] {
        tracks.values.filter(\.eligible).map(\.hint).sorted { $0.priority < $1.priority }
    }

    /// Call once per analysis frame.
    public mutating func update(time: Double, poseHints: [PoseHint], composition: String,
                                deviceMotion: Double) -> HintDisplay {
        let dt = lastTime.map { max(0, min(1, time - $0)) } ?? 1
        lastTime = time
        lastComposition = composition
        let a = 1 - exp(-dt / config.presenceTime)
        let present = Dictionary(poseHints.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })

        for id in Set(tracks.keys).union(present.keys) {
            var t = tracks[id] ?? Track(hint: present[id]!, presence: 0, eligible: false)
            if let h = present[id] { t.hint = h }   // text may change (e.g. light side)
            t.presence += a * ((present[id] != nil ? 1 : 0) - t.presence)
            if !t.eligible && t.presence >= config.enter { t.eligible = true }
            if t.eligible && t.presence < config.exit { t.eligible = false }
            if t.presence < 0.01 && !t.eligible { tracks[id] = nil } else { tracks[id] = t }
        }

        let list = eligible
        if let sel = userSelected, !list.contains(where: { $0.id == sel }), sel != Self.compositionID {
            userSelected = nil
        }

        let target: PoseHint? = {
            if let sel = userSelected {
                return sel == Self.compositionID ? nil : list.first { $0.id == sel }
            }
            guard let best = list.first else { return nil }
            // Keep the current tip for minDisplay unless something much more urgent appears.
            if let cur = shownID, let curHint = list.first(where: { $0.id == cur }),
               time - shownSince < config.minDisplay,
               best.priority > curHint.priority - config.urgentPriorityGap {
                return curHint
            }
            return best
        }()

        let id = target?.id ?? Self.compositionID
        if id != shownID { shownID = id; shownSince = time }
        let badge = deviceMotion > config.deviceMotionLimit ? "保持稳定" : nil
        let all = [Self.compositionID] + list.map(\.id)
        return HintDisplay(text: target?.text ?? composition, hintID: target?.id, badge: badge,
                           index: all.firstIndex(of: id) ?? 0, count: all.count)
    }

    /// User tapped "切换拍摄建议": step through [composition] + eligible tips by id.
    public mutating func cycle() {
        let all = [Self.compositionID] + eligible.map(\.id)
        let cur = userSelected ?? shownID ?? Self.compositionID
        let i = all.firstIndex(of: cur) ?? 0
        userSelected = all[(i + 1) % all.count]
    }

    /// Return to automatic choice (e.g. when the scene or camera changes).
    public mutating func resetSelection() { userSelected = nil }

    static let compositionID = "__composition__"
}
