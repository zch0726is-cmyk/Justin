// LumaPolicy — the decisions of the model layer, in plain C so they can be
// unit-tested on any machine (ipa-patch/tests/test_policy.c). No locking:
// callers serialise access to each struct.
//
//   scheduler   when a model may run: thermal state, Low Power Mode, measured
//               latency (the model never takes more than ~1/3 of the time),
//               one job in flight, and a circuit breaker after repeated failures
//   tracker     scene probabilities smoothed over time with hysteresis, so the
//               keyword group does not flicker between frames
//   fusion      the still score handed to the app (Apple's scale, -1...1) and
//               the eye-weighted face capture quality
//   lens        which camera the AI framing may use: the main camera unless
//               the framing head asks, steadily, for a wider or tighter view;
//               and no pulling back when the frame is already good
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

enum { LUMA_SCENES = 18, LUMA_LIGHT_CLASSES = 6 };

/// luma_train.taxonomy.SCENE_CLASSES order.
enum {
    LUMA_SCENE_PORTRAIT = 0, LUMA_SCENE_GROUP = 1, LUMA_SCENE_FOOD = 2, LUMA_SCENE_NIGHT_CITY = 5,
    LUMA_SCENE_SUNSET = 11, LUMA_SCENE_INDOOR = 15,
};
/// Lighting condition order (export_vision.py, lighting[8...13]).
enum { LUMA_LIGHT_NIGHT = 0, LUMA_LIGHT_GOLDEN = 1, LUMA_LIGHT_SUNNY = 2, LUMA_LIGHT_OVERCAST = 3,
       LUMA_LIGHT_ARTIFICIAL = 4, LUMA_LIGHT_DAYLIGHT = 5 };

/// One LumaVision pass (see training/hf/export_vision.py for the layout).
typedef struct {
    float scene[LUMA_SCENES];  // probabilities
    float aesthetic[3];        // AVA score 1...10, preference log-odds, z
    float composition[8];      // z: GAIC crop, AADB overall, thirds, balance, symmetry, repetition, object, DoF
    float lighting[14];        // z: AADB light, SPAQ MOS, brightness, colour, contrast, noise, sharpness,
                               // KonIQ; then the 6 lighting condition probabilities
    float portrait[2];         // z: portrait aesthetics; P(eyes open)
    float framing[4];          // view score z; zoom = log of the wanted linear scale change (+ tighter);
                               // P(wider), P(tighter). NAN when the model has no framing head.
} LumaVisionOut;

/// Keyword group of the 0.12 app for each scene class: 0 none, 1 scenery, 2 food, 3 city
/// (the LumaCategory values of LumaLabels.h).
extern const int luma_scene_group[LUMA_SCENES];

// ---- scheduler

typedef struct {
    double last_start;      // time of the last started job
    double latency;         // smoothed job duration (s), 0 until measured
    int in_flight;
    int fail_streak;
    int trips;              // breaker trips so far (backoff doubles each time)
    double disabled_until;  // breaker open until this time
    // counters for the stats line
    unsigned runs, failures, skipped_busy, skipped_early;
} luma_sched;

/// Thermal state as NSProcessInfoThermalState: 0 nominal, 1 fair, 2 serious, 3 critical.
/// Returns the minimum time between two viewfinder jobs; INFINITY = do not run.
double luma_sched_interval(const luma_sched *s, int thermal, int low_power);

/// Claims a viewfinder slot: 1 if a job may start now (and marks it in flight).
int luma_sched_begin_live(luma_sched *s, double now, int thermal, int low_power);

/// Claims an on-demand job (still analysis, depth): only the breaker can refuse.
int luma_sched_begin_demand(luma_sched *s, double now);

/// Ends the job started at s->last_start (or at `started` for on-demand jobs).
void luma_sched_end(luma_sched *s, double started, double now, int ok);

// ---- scene tracker

typedef struct {
    float smooth[LUMA_SCENES];
    double updated;      // time of the last update, 0 = never
    int decision;        // -1 undecided (the app's own labels decide), else a keyword group 0...3
} luma_tracker;

void luma_tracker_reset(luma_tracker *t);
void luma_tracker_update(luma_tracker *t, const float probs[LUMA_SCENES], double now);
/// The keyword group to keep, or -1 when the model has no confident, recent opinion.
int luma_tracker_decision(const luma_tracker *t, double now);
/// Smoothed probability that people are the subject (portrait + group), 0 when stale.
float luma_tracker_people(const luma_tracker *t, double now);

// ---- fusion

/// The still score given to the app in place of Apple's overallScore: Apple's
/// value (if finite) blended 40/60 with the squashed weighted z of the heads.
float luma_fused_score(float apple, const LumaVisionOut *v);
/// The weighted z of the heads alone (also used by LumaApple's fusedZ).
double luma_fused_z(const LumaVisionOut *v);

/// Whether a face box (normalised width, height) is large enough for the eye head.
int luma_face_eligible(double width, double height);
/// Face capture quality weighted by the eyes-open probability.
float luma_face_quality(float apple_quality, float eyes_open);

// ---- lens

/// Smoothed framing opinion of the viewfinder passes. Zooms are display zoom
/// factors (the numbers on the app's lens buttons: 0.5, 1, 2, 4 ...).
typedef struct {
    double log_want;      // smoothed log of the display zoom the head wants
    float wider, tighter; // smoothed P(wider), P(tighter)
    float score;          // smoothed view score z (for the log; relative, so not a gate)
    double updated;       // time of the last update, 0 = never
    int base;             // lens the floor sits on (index into the caller's list), -1 = main
    int pending;          // lens the head has been asking for, -1 = none
    double pending_since, switched;
    unsigned holds, switches;  // counters for the stats line
} luma_lens;

void luma_lens_reset(luma_lens *l);
/// One viewfinder pass: framing[4] as LumaVisionOut.framing, on a frame shown at `display_zoom`.
void luma_lens_update(luma_lens *l, const float framing[4], double display_zoom, double now);
/// Index of the main camera in `lenses` (ascending display zooms): the one nearest 1x.
int luma_lens_main(const double *lenses, int n);
/// The zoom range (display units) to hand the app's framer for this decision.
/// lo is the floor: the main camera unless the head steadily wants the
/// ultra-wide or a telephoto; when the frame is already good, lo rises to just
/// below `current` (inside the app's deadband), so the app does not pull back.
/// hi is INFINITY (the app's own limits apply). Returns 1 when holding.
/// The caller clamps to the device.
int luma_lens_band(luma_lens *l, const double *lenses, int n, double current, double now, double *lo,
                   double *hi);

#ifdef __cplusplus
}
#endif
