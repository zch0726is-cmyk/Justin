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
typedef struct LumaVisionOut {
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

// ---- tracking shot (跟拍): motion features and the virtual camera

enum { LUMA_MOTION_HIST = 16, LUMA_MOTION_IN = LUMA_MOTION_HIST * 4 + 4, LUMA_MOTION_H = 4,
       LUMA_MOTION_OUT = LUMA_MOTION_H * 3 * 2 };
/// Seconds between history steps, and the predicted horizons (training/hf/train_motion.py).
#define LUMA_MOTION_DT (1.0 / 15.0)
extern const double luma_motion_horizon[LUMA_MOTION_H];  // 0.2, 0.4, 0.6, 1.0 s

/// A subject box: centre and size, x and w in units of the frame WIDTH, y and h of the HEIGHT (0...1).
typedef struct { double x, y, w, h; } luma_box;

/// Box history of the tracked subject (the tracker's boxes, any rate), newest last.
enum { LUMA_TRACK_CAP = 96 };
typedef struct {
    luma_box box[LUMA_TRACK_CAP];
    double t[LUMA_TRACK_CAP];
    int n;
} luma_track;

void luma_track_reset(luma_track *k);
void luma_track_push(luma_track *k, luma_box b, double t);
/// LumaMotion's input from the track, resampled at 15 Hz up to time `now`; `aspect` = frame width /
/// height. 0 when the track does not cover the last second.
int luma_motion_features(const luma_track *k, double now, double aspect, float out[LUMA_MOTION_IN]);
/// LumaMotion's output (or a constant-velocity guess when the model is missing) -> predicted boxes
/// and their 1-sigma centre radius (frame-height units) at the horizons.
void luma_motion_decode(const luma_box *latest, double aspect, const float motion[LUMA_MOTION_OUT],
                        luma_box pred[LUMA_MOTION_H], double sigma[LUMA_MOTION_H]);
/// Constant velocity over the last 0.2 s, in LumaMotion's output layout (the fallback).
void luma_motion_const_velocity(const float in[LUMA_MOTION_IN], float out[LUMA_MOTION_OUT]);

/// The virtual camera: a crop of the frame (same aspect as the frame) that follows the subject.
typedef struct {
    double cx, cy, f;        // crop centre (frame fractions) and size (fraction of the frame, 1 = all)
    double vx, vy, vf;       // spring velocities
    double updated;          // time of the last step, 0 = not started
    double last_seen;        // time the subject was last tracked
    int hint_x, hint_y;      // -1 / 0 / +1: turn the phone left / right, up / down to keep the subject
    double min_f;            // smallest crop (keeps the output resolution), e.g. 0.5 of a 4K frame
    double bx, by, bt;       // the last box seen and when (for the measured velocity)
    double mvx, mvy;         // the subject's measured velocity (frame fractions / s, smoothed)
} luma_follow;

void luma_follow_reset(luma_follow *c, double min_f);
/// One frame. `seen`: the subject is tracked now (box valid); pred / sigma from luma_motion_decode.
void luma_follow_step(luma_follow *c, int seen, const luma_box *box, const luma_box pred[LUMA_MOTION_H],
                      const double sigma[LUMA_MOTION_H], double aspect, double now);

// ---- tap-to-compose: frame one object instead of the whole scene

/// A candidate framing for a tapped object: a crop of the current frame (same aspect),
/// centre and size in frame fractions, and where the object sits inside it.
typedef struct { double cx, cy, f, u, v; } luma_compose_crop;

enum { LUMA_COMPOSE_MAX = 12 };
/// Candidate crops around `object` (frame fractions): the object fills 35 / 50 / 65 % of the
/// crop's height (or width, if wider), placed on the left third, the centre or the right third
/// (and a little above the middle when it is tall, as people are). Crops are kept inside the frame.
int luma_compose_candidates(const luma_box *object, luma_compose_crop out[LUMA_COMPOSE_MAX]);
/// The framing model's view score adjusted for resolution: very tight crops cost detail.
double luma_compose_score(double view_z, const luma_compose_crop *c);

/// Guidance once the zoom is applied: the object is at `now` (frame fractions) and should be at
/// (u, v). Sets turn_x / turn_y to -1 / 0 / +1 (turn the phone left / right, up / down) and returns
/// 1 when it is close enough to call the framing done.
int luma_compose_guide(const luma_box *now, double u, double v, int *turn_x, int *turn_y);

#ifdef __cplusplus
}
#endif
