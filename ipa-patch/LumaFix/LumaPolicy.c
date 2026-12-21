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

// ---- tracking shot

const double luma_motion_horizon[LUMA_MOTION_H] = {0.2, 0.4, 0.6, 1.0};

void luma_track_reset(luma_track *k) { k->n = 0; }

void luma_track_push(luma_track *k, luma_box b, double t) {
    if (!(b.w > 0) || !(b.h > 0) || !isfinite(b.x) || !isfinite(b.y) || !isfinite(t)) return;
    if (k->n && t <= k->t[k->n - 1]) return;
    if (k->n == LUMA_TRACK_CAP) {
        memmove(k->box, k->box + 1, sizeof(luma_box) * (LUMA_TRACK_CAP - 1));
        memmove(k->t, k->t + 1, sizeof(double) * (LUMA_TRACK_CAP - 1));
        k->n--;
    }
    k->box[k->n] = b;
    k->t[k->n] = t;
    k->n++;
}

/// The box at time t by linear interpolation (0 outside the track or across a gap > 0.3 s).
static int track_at(const luma_track *k, double t, luma_box *out) {
    if (k->n == 0 || t < k->t[0] - 1e-6 || t > k->t[k->n - 1] + 1e-6) return 0;
    if (k->n == 1) { *out = k->box[0]; return 1; }
    int i = 0;
    while (i < k->n - 2 && k->t[i + 1] < t) i++;
    double dt = k->t[i + 1] - k->t[i];
    if (dt > 0.3) return 0;
    double a = dt > 0 ? (t - k->t[i]) / dt : 0;
    if (a < 0) a = 0;
    if (a > 1) a = 1;
    const luma_box *p = &k->box[i], *q = &k->box[i + 1];
    *out = (luma_box){p->x + a * (q->x - p->x), p->y + a * (q->y - p->y), p->w + a * (q->w - p->w),
                      p->h + a * (q->h - p->h)};
    return 1;
}

// The model works in frame-HEIGHT units for both axes (as the training data).
int luma_motion_features(const luma_track *k, double now, double aspect, float out[LUMA_MOTION_IN]) {
    if (k->n == 0 || !(aspect > 0)) return 0;
    double t_end = k->t[k->n - 1] < now ? k->t[k->n - 1] : now;
    luma_box hb[LUMA_MOTION_HIST];
    for (int j = 0; j < LUMA_MOTION_HIST; j++) {
        double t = t_end - (LUMA_MOTION_HIST - 1 - j) * LUMA_MOTION_DT;
        if (!track_at(k, t, &hb[j])) return 0;
    }
    double cx0 = hb[LUMA_MOTION_HIST - 1].x * aspect, cy0 = hb[LUMA_MOTION_HIST - 1].y;
    double w0 = hb[LUMA_MOTION_HIST - 1].w * aspect, h0 = hb[LUMA_MOTION_HIST - 1].h;
    double s0 = sqrt(w0 * h0);
    for (int j = 0; j < LUMA_MOTION_HIST; j++) {
        out[4 * j + 0] = (float)((hb[j].x * aspect - cx0) / s0);
        out[4 * j + 1] = (float)((hb[j].y - cy0) / s0);
        out[4 * j + 2] = (float)log(hb[j].w * aspect / w0);
        out[4 * j + 3] = (float)log(hb[j].h / h0);
    }
    float *c = out + 4 * LUMA_MOTION_HIST;
    c[0] = (float)(cx0 / aspect);
    c[1] = (float)cy0;
    c[2] = (float)log(s0);
    c[3] = (float)log(w0 / h0);
    return 1;
}

void luma_motion_const_velocity(const float in[LUMA_MOTION_IN], float out[LUMA_MOTION_OUT]) {
    const int k = 3, last = LUMA_MOTION_HIST - 1;
    double vx = (in[4 * last] - in[4 * (last - k)]) / k, vy = (in[4 * last + 1] - in[4 * (last - k) + 1]) / k;
    double vs = (0.5 * (in[4 * last + 2] + in[4 * last + 3]) - 0.5 * (in[4 * (last - k) + 2] + in[4 * (last - k) + 3])) / k;
    for (int j = 0; j < LUMA_MOTION_H; j++) {
        double steps = luma_motion_horizon[j] / LUMA_MOTION_DT;
        out[3 * j + 0] = (float)(vx * steps);
        out[3 * j + 1] = (float)(vy * steps);
        out[3 * j + 2] = (float)(vs * steps);
        for (int d = 0; d < 3; d++) out[3 * LUMA_MOTION_H + 3 * j + d] = (float)log(0.25 + 0.5 * steps / 15.0);
    }
}

void luma_motion_decode(const luma_box *b, double aspect, const float m[LUMA_MOTION_OUT], luma_box pred[LUMA_MOTION_H],
                        double sigma[LUMA_MOTION_H]) {
    double w0 = b->w * aspect, h0 = b->h, s0 = sqrt(w0 * h0);
    for (int j = 0; j < LUMA_MOTION_H; j++) {
        double dx = m[3 * j], dy = m[3 * j + 1], ds = m[3 * j + 2];
        if (!isfinite(dx) || !isfinite(dy) || !isfinite(ds)) dx = dy = ds = 0;
        double scale = exp(ds < -1 ? -1 : ds > 1 ? 1 : ds);
        pred[j] = (luma_box){b->x + dx * s0 / aspect, b->y + dy * s0, b->w * scale, b->h * scale};
        double lvx = m[3 * LUMA_MOTION_H + 3 * j], lvy = m[3 * LUMA_MOTION_H + 3 * j + 1];
        double var = (isfinite(lvx) ? exp(lvx) : 1) + (isfinite(lvy) ? exp(lvy) : 1);
        sigma[j] = sqrt(var / 2) * s0;
    }
}

static const double kFollowFill = 0.55;     // the subject takes at most this share of the crop
static const double kLeadMax = 0.17;        // lead room: up to 1/6 of the crop ahead of the subject
static const double kLeadHorizon = 2;       // index of the 0.6 s prediction
static const double kTauPos = 0.35, kTauZoom = 0.8;  // spring time constants (s)
static const double kDeadZone = 0.015;      // ignore target moves smaller than this (frame fractions)
static const double kLostHold = 1.0, kLostWiden = 3.0;  // hold, then widen to the full frame

static void spring(double *x, double *v, double target, double target_v, double tau, double dt) {
    // critically damped, with the target's own velocity fed forward (no lag behind a moving
    // subject): x'' = w^2 (target - x) + 2 w (target' - x')
    double w = 2.0 / tau;
    double a = w * w * (target - *x) + 2 * w * (target_v - *v);
    *v += a * dt;
    *x += *v * dt;
}

void luma_follow_reset(luma_follow *c, double min_f) {
    memset(c, 0, sizeof *c);
    c->cx = c->cy = 0.5;
    c->f = 1.0;
    c->min_f = min_f > 0.2 && min_f <= 1 ? min_f : 0.5;
}

void luma_follow_step(luma_follow *c, int seen, const luma_box *box, const luma_box pred[LUMA_MOTION_H],
                      const double sigma[LUMA_MOTION_H], double aspect, double now) {
    double dt = c->updated > 0 ? now - c->updated : 0;
    if (dt < 0 || dt > 0.5) dt = 0;
    c->updated = now;
    double tx = c->cx, ty = c->cy, tf = c->f, tvx = 0, tvy = 0;
    c->hint_x = c->hint_y = 0;
    if (seen && box) {
        c->last_seen = now;
        // size: the subject fills at most kFollowFill of the crop
        tf = fmax(box->h, box->w) / kFollowFill;
        tf = fmin(1.0, fmax(c->min_f, tf));
        // aim: where the subject will be in 0.6 s, trusted less when the model is unsure
        const luma_box *p = &pred[(int)kLeadHorizon];
        double conf = 1.0 / (1.0 + sigma[(int)kLeadHorizon] / fmax(box->h, 1e-3));
        double mx = (p->x - box->x) * conf, my = (p->y - box->y) * conf;
        // lead room: the crop centre sits ahead of the subject in the direction of motion
        double lead_x = fmax(-kLeadMax * tf, fmin(kLeadMax * tf, 1.2 * mx));
        double lead_y = fmax(-0.08 * tf, fmin(0.08 * tf, 0.8 * my));
        tx = box->x + lead_x;
        ty = box->y + lead_y;
        // feed-forward: the subject's MEASURED velocity (smoothed over ~0.2 s), so the damped camera
        // keeps pace; the prediction only decides the lead. A small dead band: tracker noise is not motion.
        int repeat = box->x == c->bx && box->y == c->by && now - c->bt < 0.1;  // the same box again (tracker runs at 15 Hz)
        if (repeat) {
            // no new measurement: keep the estimate
        } else if (c->bt > 0 && now - c->bt > 1e-3 && now - c->bt < 0.5) {
            double a = 1 - exp(-(now - c->bt) / 0.2);
            c->mvx += a * ((box->x - c->bx) / (now - c->bt) - c->mvx);
            c->mvy += a * ((box->y - c->by) / (now - c->bt) - c->mvy);
        } else if (c->bt == 0 || now - c->bt >= 0.5) {
            c->mvx = c->mvy = 0;
        }
        if (!repeat && now - c->bt > 1e-3) c->bx = box->x, c->by = box->y, c->bt = now;
        tvx = copysign(fmax(0.0, fabs(c->mvx) - 0.04), c->mvx);
        tvy = copysign(fmax(0.0, fabs(c->mvy) - 0.04), c->mvy);
        // the subject will leave the frame: ask for a pan (the crop cannot follow past the edge)
        const luma_box *far = &pred[LUMA_MOTION_H - 1];
        double ex = far->x, ey = far->y;
        if ((ex - far->w / 2 < 0.02 && mx < 0) || box->x - box->w / 2 < 0.01) c->hint_x = -1;
        if ((ex + far->w / 2 > 0.98 && mx > 0) || box->x + box->w / 2 > 0.99) c->hint_x = +1;
        if ((ey - far->h / 2 < 0.02 && my < 0) || box->y - box->h / 2 < 0.01) c->hint_y = -1;
        if ((ey + far->h / 2 > 0.98 && my > 0) || box->y + box->h / 2 > 0.99) c->hint_y = +1;
        (void)aspect;
    } else if (c->updated > 0 && now - c->last_seen > kLostHold) {
        // lost: widen slowly to the whole frame, centred
        double a = fmin(1.0, (now - c->last_seen - kLostHold) / kLostWiden);
        tf = c->f + a * (1.0 - c->f);
        tx = c->cx + a * (0.5 - c->cx);
        ty = c->cy + a * (0.5 - c->cy);
    }
    if (dt == 0) {  // first frame: jump
        c->cx = tx;
        c->cy = ty;
        c->f = tf;
    } else {
        if (fabs(tx - c->cx) < kDeadZone && fabs(c->vx) < 0.05 && fabs(tvx) < 0.05) tx = c->cx, tvx = 0;
        if (fabs(ty - c->cy) < kDeadZone && fabs(c->vy) < 0.05 && fabs(tvy) < 0.05) ty = c->cy, tvy = 0;
        spring(&c->cx, &c->vx, tx, tvx, kTauPos, dt);
        spring(&c->cy, &c->vy, ty, tvy, kTauPos, dt);
        spring(&c->f, &c->vf, tf, 0, kTauZoom, dt);
    }
    // keep the crop inside the frame
    c->f = fmin(1.0, fmax(c->min_f, c->f));
    double h = c->f / 2;
    if (c->cx < h) { c->cx = h; c->vx = 0; }
    if (c->cx > 1 - h) { c->cx = 1 - h; c->vx = 0; }
    if (c->cy < h) { c->cy = h; c->vy = 0; }
    if (c->cy > 1 - h) { c->cy = 1 - h; c->vy = 0; }
}

// ---- tap-to-compose

int luma_compose_candidates(const luma_box *o, luma_compose_crop out[LUMA_COMPOSE_MAX]) {
    static const double fills[3] = {0.35, 0.5, 0.65};
    static const double us[3] = {1.0 / 3.0, 0.5, 2.0 / 3.0};
    if (!(o->w > 0) || !(o->h > 0)) return 0;
    int n = 0;
    double tall = o->h > 1.3 * o->w;  // people, bottles, towers: a little above the middle
    for (int i = 0; i < 3; i++) {
        double f = fmax(o->h, o->w) / fills[i];
        if (f > 1) f = 1;
        if (f < 0.15) f = 0.15;
        for (int j = 0; j < 3 && n < LUMA_COMPOSE_MAX; j++) {
            double v = tall ? 0.45 : 0.5;
            double cx = o->x - (us[j] - 0.5) * f, cy = o->y - (v - 0.5) * f;
            double h = f / 2;
            cx = fmin(1 - h, fmax(h, cx));  // inside the frame (the content outside is unknown)
            cy = fmin(1 - h, fmax(h, cy));
            luma_compose_crop c = {cx, cy, f, (o->x - (cx - h)) / f, (o->y - (cy - h)) / f};
            // the object must stay whole inside the crop
            if (o->x - o->w / 2 < cx - h - 1e-6 || o->x + o->w / 2 > cx + h + 1e-6 ||
                o->y - o->h / 2 < cy - h - 1e-6 || o->y + o->h / 2 > cy + h + 1e-6)
                continue;
            int dup = 0;
            for (int k = 0; k < n; k++)
                if (fabs(out[k].cx - c.cx) < 0.01 && fabs(out[k].cy - c.cy) < 0.01 && fabs(out[k].f - c.f) < 0.01) dup = 1;
            if (!dup) out[n++] = c;
        }
    }
    return n;
}

double luma_compose_score(double view_z, const luma_compose_crop *c) {
    if (!isfinite(view_z)) view_z = 0;
    return view_z - 1.0 * fmax(0.0, 0.4 - c->f) / 0.4;
}

int luma_compose_guide(const luma_box *now, double u, double v, int *turn_x, int *turn_y) {
    const double tol = 0.05;
    double dx = u - now->x, dy = v - now->y;  // where the object has to move in the frame
    // to move the object right in the picture, the phone turns left (and down for up)
    *turn_x = dx > tol ? -1 : dx < -tol ? +1 : 0;
    *turn_y = dy > tol ? -1 : dy < -tol ? +1 : 0;
    return fabs(dx) <= tol && fabs(dy) <= tol;
}
