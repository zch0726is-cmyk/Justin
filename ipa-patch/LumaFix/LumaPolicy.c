// See LumaPolicy.h.
#include "LumaPolicy.h"

#include <math.h>
#include <string.h>

const int luma_scene_group[LUMA_SCENES] = {
    0, 0, 2, 3, 3, 3,  // portrait group food architecture street nightCity
    1, 1, 1, 1, 1, 1,  // mountain coast lakeReflection forest snow sunset
    1, 1, 0, 0, 0, 0,  // sky flower pet indoor document general
};

// ---- scheduler

static const double kBaseInterval[3] = {0.2, 0.35, 1.0};  // nominal, fair, serious
static const double kDutyFactor = 3.0;                    // the model uses at most ~1/3 of the time
static const double kMaxInterval = 2.0;
static const int kBreakerFailures = 3;
static const double kBreakerBase = 30.0, kBreakerMax = 300.0;

double luma_sched_interval(const luma_sched *s, int thermal, int low_power) {
    if (thermal < 0) thermal = 0;
    if (thermal >= 3) return INFINITY;
    double interval = kBaseInterval[thermal] * (low_power ? 2.0 : 1.0);
    if (s->latency > 0 && kDutyFactor * s->latency > interval) interval = kDutyFactor * s->latency;
    return interval < kMaxInterval ? interval : kMaxInterval;
}

int luma_sched_begin_live(luma_sched *s, double now, int thermal, int low_power) {
    if (s->in_flight) {
        s->skipped_busy++;
        return 0;
    }
    double interval = luma_sched_interval(s, thermal, low_power);
    if (now < s->disabled_until || !isfinite(interval) || (s->last_start > 0 && now - s->last_start < interval)) {
        s->skipped_early++;
        return 0;
    }
    s->in_flight = 1;
    s->last_start = now;
    return 1;
}

int luma_sched_begin_demand(luma_sched *s, double now) {
    if (now < s->disabled_until) {
        s->skipped_early++;
        return 0;
    }
    return 1;
}

void luma_sched_end(luma_sched *s, double started, double now, int ok) {
    s->in_flight = 0;
    if (ok) {
        double d = now - started;
        if (d < 0) d = 0;
        s->latency = s->latency > 0 ? 0.8 * s->latency + 0.2 * d : d;
        s->fail_streak = 0;
        s->runs++;
        return;
    }
    s->failures++;
    if (++s->fail_streak >= kBreakerFailures) {
        double backoff = kBreakerBase * pow(2.0, s->trips);
        s->disabled_until = now + (backoff < kBreakerMax ? backoff : kBreakerMax);
        s->trips++;
        s->fail_streak = 0;
    }
}

// ---- scene tracker

static const double kTau = 0.5;       // smoothing time constant (s)
static const double kRestart = 2.0;   // a gap this long starts over (new scene, app was paused)
static const double kStale = 1.5;     // no update for this long: no opinion
static const float kEnter = 0.6f, kExit = 0.45f, kSwitchMargin = 0.15f;

void luma_tracker_reset(luma_tracker *t) {
    memset(t, 0, sizeof *t);
    t->decision = -1;
}

static void groups(const float *p, float g[4]) {
    g[0] = g[1] = g[2] = g[3] = 0;
    for (int i = 0; i < LUMA_SCENES; i++) g[luma_scene_group[i]] += p[i];
}

void luma_tracker_update(luma_tracker *t, const float probs[LUMA_SCENES], double now) {
    for (int i = 0; i < LUMA_SCENES; i++)
        if (!isfinite(probs[i])) return;
    double dt = now - t->updated;
    if (t->updated <= 0 || dt > kRestart || dt < 0) {
        memcpy(t->smooth, probs, sizeof t->smooth);
        t->decision = -1;
    } else {
        float a = (float)(1.0 - exp(-dt / kTau));
        for (int i = 0; i < LUMA_SCENES; i++) t->smooth[i] += a * (probs[i] - t->smooth[i]);
    }
    t->updated = now;

    float g[4];
    groups(t->smooth, g);
    int best = 0;
    for (int c = 1; c < 4; c++)
        if (g[c] > g[best]) best = c;
    if (t->decision < 0) {
        if (g[best] >= kEnter) t->decision = best;
    } else if (best != t->decision && g[best] >= kEnter && g[best] - g[t->decision] >= kSwitchMargin) {
        t->decision = best;
    } else if (g[t->decision] < kExit) {
        t->decision = g[best] >= kEnter ? best : -1;
    }
}

int luma_tracker_decision(const luma_tracker *t, double now) {
    if (t->updated <= 0 || now - t->updated > kStale) return -1;
    return t->decision;
}

float luma_tracker_people(const luma_tracker *t, double now) {
    if (t->updated <= 0 || now - t->updated > kStale) return 0;
    return t->smooth[LUMA_SCENE_PORTRAIT] + t->smooth[LUMA_SCENE_GROUP];
}

// ---- fusion

static double finite_or(double v, double fallback) { return isfinite(v) ? v : fallback; }
static double clampd(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

double luma_fused_z(const LumaVisionOut *v) {
    double zA = finite_or(v->aesthetic[2], 0);
    double zC = 0.6 * finite_or(v->composition[0], 0) + 0.4 * finite_or(v->composition[1], 0);
    // Lighting: at night sharpness decides more pictures than anything else.
    double night = clampd(finite_or(v->lighting[8 + LUMA_LIGHT_NIGHT], 0), 0, 1);
    double day = 0.4 * finite_or(v->lighting[0], 0) + 0.3 * finite_or(v->lighting[1], 0) +
                 0.3 * finite_or(v->lighting[7], 0);
    double dark = 0.3 * finite_or(v->lighting[0], 0) + 0.2 * finite_or(v->lighting[1], 0) +
                  0.2 * finite_or(v->lighting[7], 0) + 0.3 * finite_or(v->lighting[6], 0);
    double zL = (1 - night) * day + night * dark;
    // People: blend continuously, so two crops of one photo never land on
    // different formulas because one of them is at 0.49 and the other at 0.51.
    double people = clampd(finite_or(v->scene[LUMA_SCENE_PORTRAIT], 0) + finite_or(v->scene[LUMA_SCENE_GROUP], 0), 0, 1);
    double p = clampd((people - 0.3) / 0.4, 0, 1);
    double zP = 0.8 * finite_or(v->portrait[0], 0) + 0.2 * finite_or(v->composition[7], 0);
    double without = 0.40 * zA + 0.35 * zC + 0.25 * zL;
    double with = 0.30 * zA + 0.25 * zC + 0.20 * zL + 0.25 * zP;
    return clampd((1 - p) * without + p * with, -4, 4);
}

float luma_fused_score(float apple, const LumaVisionOut *v) {
    double ours = tanh(luma_fused_z(v) / 2.0);
    return isfinite(apple) ? (float)(0.4 * clampd(apple, -1, 1) + 0.6 * ours) : (float)ours;
}

int luma_face_eligible(double width, double height) {
    return isfinite(width) && isfinite(height) && (width < height ? width : height) >= 0.05;
}

float luma_face_quality(float apple_quality, float eyes_open) {
    if (!isfinite(apple_quality)) return apple_quality;
    double e = clampd(finite_or(eyes_open, 1), 0, 1);
    return (float)(apple_quality * (0.25 + 0.75 * e));
}

// ---- lens

static const double kLensTau = 0.6;           // smoothing time constant (s)
static const double kLensRestart = 2.0;       // gap after which smoothing starts over
static const double kLensStale = 1.5;         // no recent opinion: back to the main camera
static const double kLensDwell = 2.0;         // at least this long on a lens before the next switch
static const double kWideEnter = 0.78;        // want <= 0.78 x main (with P(wider) > 0.6) ...
static const double kWideExit = 0.9;          // ... until the want is back above 0.9 x main
static const double kTeleEnter = 0.9;         // want >= 0.9 x the telephoto (with P(tighter) > 0.4) ...
static const double kTeleExit = 0.7;          // ... until it falls below 0.7 x it
static const double kWaitWide = 1.0, kWaitTele = 1.2, kWaitMain = 0.6;  // how long the want must last
static const double kHoldBand = 1.12;         // inside the app's own 1.18 deadband
// Validation (hf/train_framing.py, CPC/GAIC/FCDB/CUHK views): P(wider) > 0.6 is right 70 % of the
// time (true zoom -0.35 on average when it fires); P(tighter) is rarely confident, so the telephoto
// mostly comes from the app's own zoom-in, which starts from the main camera now.
static const double kHoldNear = 0.12;         // |log(want / current)| that counts as "already right"
static const float kHoldKeep = 0.6f;          // P(keep) needed to hold

void luma_lens_reset(luma_lens *l) {
    memset(l, 0, sizeof *l);
    l->base = -1;
    l->pending = -1;
}

void luma_lens_update(luma_lens *l, const float f[4], double display_zoom, double now) {
    if (!(display_zoom > 0) || !isfinite(display_zoom)) return;
    for (int i = 0; i < 4; i++)
        if (!isfinite(f[i])) return;
    double zoom = f[1] < -1.5f ? -1.5 : f[1] > 1.5f ? 1.5 : f[1];
    double want = log(display_zoom) + zoom;
    if (l->updated <= 0 || now - l->updated > kLensRestart || now < l->updated) {
        l->log_want = want;
        l->wider = f[2];
        l->tighter = f[3];
        l->score = f[0];
    } else {
        double a = 1.0 - exp(-(now - l->updated) / kLensTau);
        l->log_want += a * (want - l->log_want);
        l->wider += (float)a * (f[2] - l->wider);
        l->tighter += (float)a * (f[3] - l->tighter);
        l->score += (float)a * (f[0] - l->score);
    }
    l->updated = now;
}

int luma_lens_main(const double *lenses, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (fabs(log(lenses[i])) < fabs(log(lenses[best]))) best = i;
    return best;
}

/// The lens the head asks for now, with hysteresis around the current base.
static int wanted_lens(const luma_lens *l, const double *lenses, int n, int main_idx, int base) {
    double want = exp(l->log_want);
    double m = lenses[main_idx];
    if (base < main_idx) {  // on the ultra-wide: stay until the want is clearly back
        if (want < m * kWideExit && l->wider > 0.3f) return base;
    } else if (base > main_idx) {  // on a telephoto: stay until the want clearly falls
        if (want >= lenses[base] * kTeleExit && l->tighter > 0.2f) return base;
    }
    if (main_idx > 0 && want <= m * kWideEnter && l->wider > 0.6f) return 0;
    for (int j = n - 1; j > main_idx; j--)
        if (want >= lenses[j] * kTeleEnter && l->tighter > 0.4f) return j;
    return main_idx;
}

int luma_lens_band(luma_lens *l, const double *lenses, int n, double current, double now, double *lo,
                   double *hi) {
    *lo = 0;
    *hi = INFINITY;
    if (n <= 0) return 0;
    int main_idx = luma_lens_main(lenses, n);
    int base = l->base < 0 || l->base >= n ? main_idx : l->base;
    int fresh = l->updated > 0 && now >= l->updated && now - l->updated < kLensStale;
    if (!fresh) {
        if (base != main_idx) l->switches++;
        base = main_idx;  // no opinion: the main camera, as the app starts
        l->pending = -1;
    } else {
        int want = wanted_lens(l, lenses, n, main_idx, base);
        if (want == base) {
            l->pending = -1;
        } else {
            if (want != l->pending) {
                l->pending = want;
                l->pending_since = now;
            }
            double wait = want < main_idx ? kWaitWide : want > main_idx ? kWaitTele : kWaitMain;
            if (now - l->pending_since >= wait && now - l->switched >= kLensDwell) {
                base = want;
                l->switched = now;
                l->pending = -1;
                l->switches++;
            }
        }
    }
    l->base = base == main_idx ? -1 : base;
    *lo = lenses[base];
    if (!fresh || !(current > 0)) return 0;
    // Already right: keep the app from pulling back (the head finds the frame good and its
    // zoom where it is). Zooming in stays with the app: its subject-box rule keeps the subject.
    // "Keep" (neither wider nor tighter) must be the head's clear answer; the view
    // score is relative to other framings of the same scene, so it is not used here.
    if (l->pending < 0 && fabs(l->log_want - log(current)) < kHoldNear && 1.0f - l->wider - l->tighter >= kHoldKeep &&
        current >= *lo) {
        *lo = current / kHoldBand;
        if (*lo < lenses[base]) *lo = lenses[base];
        l->holds++;
        return 1;
    }
    return 0;
}
