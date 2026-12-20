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
