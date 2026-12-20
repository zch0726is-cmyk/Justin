import Foundation

/// Temporal smoothing + hysteresis for scene decisions.
///
/// Luma 0.12's `Stabilizer.feed` replaced the whole live `Plan` every analysis
/// frame and only kept the *scene label* until the new label had been seen on
/// 2 consecutive frames. Advice, poses and crop therefore came from an
/// unconfirmed scene while the chip still showed the old one, and the scene
/// could flip every two frames.
///
/// This stabilizer works on probabilities with time-based rules, and only ever
/// outputs a committed scene. Callers must build the whole plan (advice, poses,
/// crop, look) from `committed`, never from the raw per-frame decision.
public struct SceneStabilizer: Sendable {
    public struct Config: Sendable {
        /// EMA time constant in seconds (≈ how long a change takes to show up).
        public var timeConstant: Double = 0.45
        /// Candidate must lead the committed scene by this much (smoothed).
        public var switchMargin: Double = 0.12
        /// ...and have at least this smoothed probability...
        public var enterProbability: Double = 0.40
        /// ...continuously for this long.
        public var dwell: Double = 0.7
        /// A very confident raw decision switches faster.
        public var fastProbability: Double = 0.85
        public var fastDwell: Double = 0.25
        /// Minimum time a committed scene is kept.
        public var minHold: Double = 1.2
        /// Reset smoothing after a gap (app backgrounded, camera flipped).
        public var resetGap: Double = 2.0
        public init() {}
    }

    public private(set) var committed: SceneKind = .general
    public private(set) var smoothed: [SceneKind: Double] = [:]
    public private(set) var committedAt: Double = -.infinity
    private var candidate: SceneKind?
    private var candidateSince: Double = 0
    private var lastTime: Double?
    public var config: Config

    public init(config: Config = Config()) { self.config = config }

    public mutating func reset() {
        committed = .general; smoothed = [:]; committedAt = -.infinity
        candidate = nil; lastTime = nil
    }

    /// Feed one decision taken at `time` (seconds, monotonic). Returns the committed scene.
    @discardableResult
    public mutating func feed(_ d: SceneDecision, at time: Double) -> SceneKind {
        if let last = lastTime, time - last > config.resetGap { reset() }
        let dt = lastTime.map { max(0, time - $0) } ?? config.timeConstant * 4
        lastTime = time
        let alpha = 1 - exp(-dt / config.timeConstant)
        for k in SceneKind.allCases {
            let prev = smoothed[k] ?? d.probability(k)
            smoothed[k] = prev + alpha * (d.probability(k) - prev)
        }

        // First decision after reset: commit directly if confident.
        if committedAt == -.infinity {
            if d.confidence >= config.enterProbability {
                commit(d.top, at: time)
            }
            return committed
        }

        let best = smoothed.max { $0.value < $1.value }!.key
        let lead = (smoothed[best] ?? 0) - (smoothed[committed] ?? 0)
        let rawStrong = d.top == best && d.confidence >= config.fastProbability

        guard best != committed,
              time - committedAt >= config.minHold || rawStrong,
              (smoothed[best] ?? 0) >= config.enterProbability || rawStrong,
              lead >= config.switchMargin || rawStrong
        else {
            // Dwell must be continuous: any frame that fails the test restarts it.
            candidate = nil
            return committed
        }

        if candidate != best { candidate = best; candidateSince = time }
        let needed = rawStrong ? config.fastDwell : config.dwell
        if time - candidateSince >= needed { commit(best, at: time) }
        return committed
    }

    private mutating func commit(_ k: SceneKind, at time: Double) {
        committed = k; committedAt = time; candidate = nil
    }
}
