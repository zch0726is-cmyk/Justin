// cc -std=c11 -Wall -Wextra -I../LumaFix ../LumaFix/LumaPolicy.c test_policy.c -lm -o /tmp/t && /tmp/t
#include "LumaPolicy.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            failures++;                                          \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fputc('\n', stderr);                                 \
        }                                                        \
    } while (0)

static void one_hot(float *p, int cls, float mass) {
    for (int i = 0; i < LUMA_SCENES; i++) p[i] = (1 - mass) / (LUMA_SCENES - 1);
    p[cls] = mass;
}

static void test_interval(void) {
    luma_sched s;
    memset(&s, 0, sizeof s);
    CHECK(fabs(luma_sched_interval(&s, 0, 0) - 0.2) < 1e-9, "nominal");
    CHECK(fabs(luma_sched_interval(&s, 1, 0) - 0.35) < 1e-9, "fair");
    CHECK(fabs(luma_sched_interval(&s, 2, 0) - 1.0) < 1e-9, "serious");
    CHECK(isinf(luma_sched_interval(&s, 3, 0)), "critical never runs");
    CHECK(fabs(luma_sched_interval(&s, 0, 1) - 0.4) < 1e-9, "low power doubles");
    s.latency = 0.1;  // slow device: at most a third of the time
    CHECK(fabs(luma_sched_interval(&s, 0, 0) - 0.3) < 1e-9, "duty floor %f", luma_sched_interval(&s, 0, 0));
    s.latency = 5;
    CHECK(luma_sched_interval(&s, 0, 0) <= 2.0, "capped");
}

static void test_live_slots(void) {
    luma_sched s;
    memset(&s, 0, sizeof s);
    CHECK(luma_sched_begin_live(&s, 10.0, 0, 0), "first frame runs");
    CHECK(!luma_sched_begin_live(&s, 10.3, 0, 0), "busy: skipped");
    CHECK(s.skipped_busy == 1, "busy counted");
    luma_sched_end(&s, 10.0, 10.02, 1);
    CHECK(!luma_sched_begin_live(&s, 10.1, 0, 0), "not due yet");
    CHECK(luma_sched_begin_live(&s, 10.21, 0, 0), "due after 0.2 s");
    luma_sched_end(&s, 10.21, 10.23, 1);
    CHECK(fabs(s.latency - 0.02) < 1e-9, "latency %f", s.latency);
    CHECK(!luma_sched_begin_live(&s, 30.0, 3, 0), "critical: never");
    // 30 frames/s for 2 s: about 10 jobs.
    memset(&s, 0, sizeof s);
    int jobs = 0;
    for (int f = 0; f < 60; f++) {
        double t = 100 + f / 30.0;
        if (luma_sched_begin_live(&s, t, 0, 0)) {
            jobs++;
            luma_sched_end(&s, t, t + 0.015, 1);
        }
    }
    CHECK(jobs >= 9 && jobs <= 11, "jobs in 2 s: %d", jobs);
}

static void test_breaker(void) {
    luma_sched s;
    memset(&s, 0, sizeof s);
    for (int i = 0; i < 3; i++) {
        CHECK(luma_sched_begin_demand(&s, 1.0 + i), "allowed before trip");
        luma_sched_end(&s, 1.0 + i, 1.1 + i, 0);
    }
    CHECK(!luma_sched_begin_demand(&s, 4.0), "open after 3 failures");
    CHECK(!luma_sched_begin_live(&s, 20.0, 0, 0), "live refused too");
    CHECK(luma_sched_begin_demand(&s, 3.1 + 30.0), "half-open after 30 s");
    for (int i = 0; i < 3; i++) luma_sched_end(&s, 40.0, 40.0, 0);
    CHECK(!luma_sched_begin_demand(&s, 40.0 + 59.0), "second trip backs off 60 s");
    CHECK(luma_sched_begin_demand(&s, 40.0 + 61.0), "and recovers");
    luma_sched_end(&s, 101.0, 101.1, 1);
    CHECK(s.fail_streak == 0 && s.runs == 1, "success resets the streak");
}

static void test_tracker(void) {
    luma_tracker t;
    luma_tracker_reset(&t);
    float food[LUMA_SCENES], street[LUMA_SCENES], unsure[LUMA_SCENES], indoor[LUMA_SCENES];
    one_hot(food, LUMA_SCENE_FOOD, 0.9f);
    one_hot(street, 4, 0.9f);
    one_hot(indoor, LUMA_SCENE_INDOOR, 0.9f);
    for (int i = 0; i < LUMA_SCENES; i++) unsure[i] = 1.0f / LUMA_SCENES;

    CHECK(luma_tracker_decision(&t, 1.0) == -1, "no opinion before data");
    luma_tracker_update(&t, food, 1.0);
    CHECK(luma_tracker_decision(&t, 1.0) == 2, "food decided: %d", luma_tracker_decision(&t, 1.0));
    // A single odd frame does not flip the decision.
    luma_tracker_update(&t, street, 1.2);
    CHECK(luma_tracker_decision(&t, 1.2) == 2, "one street frame keeps food");
    luma_tracker_update(&t, food, 1.4);
    // Alternating frames never flicker.
    int flips = 0, last = luma_tracker_decision(&t, 1.4);
    for (int k = 0; k < 20; k++) {
        double now = 1.6 + 0.2 * k;
        luma_tracker_update(&t, (k % 2) ? food : street, now);
        int d = luma_tracker_decision(&t, now);
        if (d != last) flips++;
        last = d;
    }
    CHECK(flips <= 1, "alternating frames flipped %d times", flips);
    // A sustained change switches within about a second.
    double now = 6.0;
    int switched_at = -1;
    for (int k = 0; k < 10; k++, now += 0.2) {
        luma_tracker_update(&t, street, now);
        if (switched_at < 0 && luma_tracker_decision(&t, now) == 3) switched_at = k;
    }
    CHECK(switched_at >= 0 && switched_at <= 6, "sustained street switched at frame %d", switched_at);
    // Indoor is a confident "no keyword group" (0), not "no opinion" (-1).
    for (int k = 0; k < 10; k++, now += 0.2) luma_tracker_update(&t, indoor, now);
    CHECK(luma_tracker_decision(&t, now) == 0, "indoor -> group 0: %d", luma_tracker_decision(&t, now));
    // Uncertain frames hand the decision back to the app's labels.
    for (int k = 0; k < 15; k++, now += 0.2) luma_tracker_update(&t, unsure, now);
    CHECK(luma_tracker_decision(&t, now) == -1, "unsure -> -1: %d", luma_tracker_decision(&t, now));
    // Stale opinion is no opinion.
    // From "unsure" back to a clear scene takes a few frames (smoothing), not one.
    luma_tracker_update(&t, food, now);
    CHECK(luma_tracker_decision(&t, now) == -1, "one food frame is not enough");
    for (int k = 1; k <= 4; k++) luma_tracker_update(&t, food, now + 0.2 * k);
    now += 0.6;
    CHECK(luma_tracker_decision(&t, now + 0.2) == 2, "food again after 1 s");
    CHECK(luma_tracker_decision(&t, now + 2.0) == -1, "stale after 1.5 s");
    CHECK(luma_tracker_people(&t, now + 2.0) == 0, "people stale");
    // After a long gap the tracker starts over instead of averaging old scenes.
    luma_tracker_update(&t, street, now + 10);
    CHECK(luma_tracker_decision(&t, now + 10) == 3, "restart picks the new scene");
    float bad[LUMA_SCENES];
    memcpy(bad, food, sizeof bad);
    bad[3] = NAN;
    luma_tracker_update(&t, bad, now + 10.2);
    CHECK(t.updated == now + 10, "non-finite input ignored");
}

static LumaVisionOut base(void) {
    LumaVisionOut v;
    memset(&v, 0, sizeof v);
    v.scene[17] = 1;  // general
    v.lighting[8 + LUMA_LIGHT_DAYLIGHT] = 1;
    return v;
}

static void test_fusion(void) {
    LumaVisionOut v = base();
    CHECK(fabsf(luma_fused_score(0, &v)) < 1e-6, "neutral heads, neutral Apple -> 0");
    CHECK(fabsf(luma_fused_score(0.5f, &v) - 0.2f) < 1e-6, "Apple weight 0.4");
    CHECK(isfinite(luma_fused_score(NAN, &v)), "no Apple score");
    v.aesthetic[2] = 1;
    float up = luma_fused_score(0, &v);
    CHECK(up > 0.05f, "better aesthetics raise the score: %f", up);
    v.aesthetic[2] = 100;
    v.composition[0] = v.composition[1] = 100;
    float hi = luma_fused_score(1, &v);
    CHECK(hi <= 1.0f && hi > 0.9f, "bounded: %f", hi);
    v.aesthetic[2] = -100;
    v.composition[0] = v.composition[1] = -100;
    CHECK(luma_fused_score(-1, &v) >= -1.0f, "bounded below");
    // Sharpness counts only at night.
    v = base();
    v.lighting[6] = 2;
    float day = luma_fused_score(0, &v);
    v.lighting[8 + LUMA_LIGHT_DAYLIGHT] = 0;
    v.lighting[8 + LUMA_LIGHT_NIGHT] = 1;
    float night = luma_fused_score(0, &v);
    CHECK(fabsf(day) < 1e-6 && night > 0.03f, "sharpness day %f night %f", day, night);
    // People blend is continuous: 0.49 and 0.51 portrait give nearly the same score.
    v = base();
    v.portrait[0] = 2;
    v.scene[17] = 0;
    v.scene[0] = 0.49f;
    v.scene[17] = 0.51f;
    float a = luma_fused_score(0, &v);
    v.scene[0] = 0.51f;
    v.scene[17] = 0.49f;
    float b = luma_fused_score(0, &v);
    CHECK(fabsf(a - b) < 0.02f, "continuous people blend: %f vs %f", a, b);
    v.scene[0] = 1;
    v.scene[17] = 0;
    CHECK(luma_fused_score(0, &v) > b, "portrait z counts for portraits");
    // The app's 0.04 margin: a clearly better crop by the heads must clear it.
    LumaVisionOut c1 = base(), c2 = base();
    c2.composition[0] = 1.0f;
    CHECK(luma_fused_score(0.1f, &c2) - luma_fused_score(0.1f, &c1) > 0.04f, "one SD better crop clears 0.04");
}

static void test_faces(void) {
    CHECK(luma_face_eligible(0.2, 0.25), "big face");
    CHECK(!luma_face_eligible(0.03, 0.04), "tiny face skipped");
    CHECK(!luma_face_eligible(NAN, 0.3), "nan");
    CHECK(fabsf(luma_face_quality(0.8f, 1) - 0.8f) < 1e-6, "open eyes keep Apple's value");
    CHECK(fabsf(luma_face_quality(0.8f, 0) - 0.2f) < 1e-6, "closed eyes quarter it");
    CHECK(fabsf(luma_face_quality(0.8f, NAN) - 0.8f) < 1e-6, "unknown eyes keep it");
}

static void feed(luma_lens *l, float score, float zoom, float wider, float tighter, double display, double t0,
                 double t1) {
    float f[4] = {score, zoom, wider, tighter};
    for (double t = t0; t <= t1 + 1e-9; t += 0.25) luma_lens_update(l, f, display, t);
}

static void test_lens(void) {
    const double triple[3] = {0.5, 1.0, 4.0};
    double lo, hi;
    luma_lens l;
    luma_lens_reset(&l);
    CHECK(luma_lens_main(triple, 3) == 1, "main is 1x");
    const double dual[2] = {1.0, 2.0};
    CHECK(luma_lens_main(dual, 2) == 0, "main is 1x on a wide + tele phone");

    // No model opinion: the floor is the main camera, the app may zoom in freely.
    CHECK(!luma_lens_band(&l, triple, 3, 0.5, 10, &lo, &hi), "no hold without opinion");
    CHECK(lo == 1.0 && isinf(hi), "main floor by default (%f %f)", lo, hi);

    // An unsure "wider" (P 0.55) never reaches the ultra-wide.
    for (double t = 5; t <= 9; t += 0.25) {
        feed(&l, 0, -1.0f, 0.55f, 0.0f, 1.0, t, t);
        luma_lens_band(&l, triple, 3, 1.0, t, &lo, &hi);
    }
    CHECK(lo == 1.0, "unsure wider keeps main (%f)", lo);
    luma_lens_reset(&l);
    // A short "wider" blip does not reach the ultra-wide.
    feed(&l, 0, -1.0f, 0.9f, 0.0f, 1.0, 10, 10.5);
    luma_lens_band(&l, triple, 3, 1.0, 10.5, &lo, &hi);
    CHECK(lo == 1.0, "blip keeps main (%f)", lo);
    // A steady one does, after a second.
    for (double t = 10.75; t <= 12.0; t += 0.25) {
        feed(&l, 0, -1.0f, 0.9f, 0.0f, 1.0, t, t);
        luma_lens_band(&l, triple, 3, 1.0, t, &lo, &hi);
    }
    CHECK(lo == 0.5, "steady wider want opens the ultra-wide (%f)", lo);
    // On the ultra-wide the head sees the wide frame and is content: stays.
    for (double t = 12.25; t <= 16.0; t += 0.25) {
        feed(&l, 0.5f, 0.0f, 0.3f, 0.1f, 0.5, t, t);
        luma_lens_band(&l, triple, 3, 0.5, t, &lo, &hi);
    }
    CHECK(l.base == 0, "content on the ultra-wide stays there");
    // Then wants a tighter frame (0.5 * e^0.9 = 1.23x): back to main after the wait.
    for (double t = 16.25; t <= 20.0; t += 0.25) {
        feed(&l, 0, 0.9f, 0.05f, 0.7f, 0.5, t, t);
        luma_lens_band(&l, triple, 3, 0.5, t, &lo, &hi);
    }
    CHECK(lo == 1.0 && l.base == -1, "back to main (%f)", lo);

    // Telephoto: wanted steadily at ~4x.
    luma_lens_reset(&l);
    for (double t = 30; t <= 34; t += 0.25) {
        feed(&l, 0, 1.2f, 0.0f, 0.9f, 1.0, t, t);
        luma_lens_band(&l, triple, 3, 1.0, t, &lo, &hi);
    }
    CHECK(lo == 1.0, "3.3x wanted is short of 0.9 x 4x: main, the app zooms digitally (%f)", lo);
    luma_lens_reset(&l);
    for (double t = 30; t <= 34; t += 0.25) {
        feed(&l, 0, 1.5f, 0.0f, 0.9f, 1.0, t, t);
        luma_lens_band(&l, triple, 3, 1.0, t, &lo, &hi);
    }
    CHECK(lo == 4.0, "steady tight want opens the telephoto (%f)", lo);
    // Stale opinion (model stopped): straight back to the main floor.
    luma_lens_band(&l, triple, 3, 4.0, 40, &lo, &hi);
    CHECK(lo == 1.0 && isinf(hi), "stale -> main (%f)", lo);

    // Good frame, want here: hold band inside the app's deadband.
    luma_lens_reset(&l);
    feed(&l, 1.0f, 0.02f, 0.1f, 0.1f, 1.3, 50, 51);
    int hold = luma_lens_band(&l, triple, 3, 1.3, 51, &lo, &hi);
    CHECK(hold && lo > 1.3 / 1.18 && lo < 1.3 && isinf(hi), "hold: no pulling back, zoom-in free (%f %f)", lo, hi);
    // Unsure head (keep only 0.4): no hold, the app decides.
    luma_lens_reset(&l);
    feed(&l, 1.0f, 0.02f, 0.3f, 0.3f, 1.3, 50, 51);
    CHECK(!luma_lens_band(&l, triple, 3, 1.3, 51, &lo, &hi), "no hold when unsure");
    // Want elsewhere: no hold.
    luma_lens_reset(&l);
    feed(&l, 1.0f, 0.4f, 0.05f, 0.3f, 1.3, 50, 51);
    CHECK(!luma_lens_band(&l, triple, 3, 1.3, 51, &lo, &hi), "no hold when the head wants tighter");
    // Dwell: no ping-pong right after a switch.
    luma_lens_reset(&l);
    for (double t = 60; t <= 61.5; t += 0.25) {
        feed(&l, 0, -1.0f, 0.9f, 0.0f, 1.0, t, t);
        luma_lens_band(&l, triple, 3, 1.0, t, &lo, &hi);
    }
    CHECK(l.base == 0, "switched to wide");
    for (double t = 61.75; t <= 62.5; t += 0.25) {
        feed(&l, 0, 1.2f, 0.0f, 0.8f, 0.5, t, t);
        luma_lens_band(&l, triple, 3, 0.5, t, &lo, &hi);
    }
    CHECK(l.base == 0, "dwell keeps the lens for 2 s");
    // Garbage in: ignored.
    luma_lens_reset(&l);
    float bad[4] = {NAN, 0, 0, 0};
    luma_lens_update(&l, bad, 1.0, 1);
    CHECK(l.updated == 0, "nan ignored");
    luma_lens_band(&l, dual, 2, 1.0, 1, &lo, &hi);
    CHECK(lo == 1.0, "dual camera main floor");
}

/// Runs the follow camera on a box path for `seconds` at 30 fps with the constant-velocity predictor.
static void run_follow(luma_follow *c, luma_track *k, double t0, double seconds, double x0, double vx, double y,
                       double h, double noise, double *last_x, double *max_jitter) {
    luma_box pred[LUMA_MOTION_H];
    double sigma[LUMA_MOTION_H];
    double prev = c->cx;
    unsigned seed = 1;
    for (double t = t0; t <= t0 + seconds + 1e-9; t += 1.0 / 30) {
        seed = seed * 1103515245u + 12345u;
        double n = noise * ((double)((seed >> 8) % 2001) / 1000.0 - 1.0);
        luma_box b = {x0 + vx * (t - t0) + n, y, h * 0.5, h};
        luma_track_push(k, b, t);
        float in[LUMA_MOTION_IN], out[LUMA_MOTION_OUT];
        if (luma_motion_features(k, t, 9.0 / 16.0, in)) {
            luma_motion_const_velocity(in, out);
            luma_motion_decode(&b, 9.0 / 16.0, out, pred, sigma);
        } else {
            for (int j = 0; j < LUMA_MOTION_H; j++) { pred[j] = b; sigma[j] = 0.05; }
        }
        luma_follow_step(c, 1, &b, pred, sigma, 9.0 / 16.0, t);
        CHECK(c->cx - c->f / 2 >= -1e-9 && c->cx + c->f / 2 <= 1 + 1e-9 && c->cy - c->f / 2 >= -1e-9 &&
              c->cy + c->f / 2 <= 1 + 1e-9, "crop inside the frame");
        if (max_jitter && t > t0 + 1.5 && fabs(c->cx - prev) > *max_jitter) *max_jitter = fabs(c->cx - prev);
        prev = c->cx;
        if (last_x) *last_x = b.x;
    }
}

static void test_follow(void) {
    // features: a box moving right at 0.1 frame widths / s, sampled at 30 fps
    luma_track k;
    luma_track_reset(&k);
    for (int i = 0; i <= 45; i++) luma_track_push(&k, (luma_box){0.3 + 0.1 * i / 30.0, 0.5, 0.1, 0.2}, i / 30.0);
    float in[LUMA_MOTION_IN], out[LUMA_MOTION_OUT];
    CHECK(luma_motion_features(&k, 1.5, 9.0 / 16.0, in), "features from 1.5 s of track");
    CHECK(fabsf(in[4 * (LUMA_MOTION_HIST - 1)]) < 1e-5f && in[0] < 0 && fabsf(in[1]) < 1e-5, "relative to the latest box");
    luma_motion_const_velocity(in, out);
    luma_box pred[LUMA_MOTION_H];
    double sigma[LUMA_MOTION_H];
    luma_box last = {0.3 + 0.1 * 1.5, 0.5, 0.1, 0.2};
    luma_motion_decode(&last, 9.0 / 16.0, out, pred, sigma);
    CHECK(fabs(pred[3].x - (last.x + 0.1)) < 1e-3, "constant velocity: 1 s ahead = +0.1 (%f)", pred[3].x - last.x);
    CHECK(fabs(pred[3].y - 0.5) < 1e-6 && sigma[3] > sigma[0], "uncertainty grows with the horizon");
    luma_track_reset(&k);
    luma_track_push(&k, last, 0);
    CHECK(!luma_motion_features(&k, 0.5, 9.0 / 16.0, in), "no features without a second of track");

    // a subject walking right: the crop follows with lead room (subject in the left part of the crop)
    luma_follow c;
    luma_follow_reset(&c, 0.5);
    luma_track_reset(&k);
    double x;
    run_follow(&c, &k, 0, 4, 0.2, 0.12, 0.55, 0.25, 0, &x, NULL);
    double pos = (x - (c.cx - c.f / 2)) / c.f;
    CHECK(c.cx > x, "crop centre ahead of the subject (%f vs %f)", c.cx, x);
    CHECK(pos > 0.25 && pos < 0.47, "subject in the left part of the crop, room ahead (%f)", pos);
    CHECK(fabs(c.f - 0.5) < 0.02, "small subject: zoomed in to the smallest crop (%f)", c.f);

    // a fast subject (0.3 frame widths / s): the crop must still lead, not trail
    luma_follow_reset(&c, 0.5);
    luma_track_reset(&k);
    run_follow(&c, &k, 5, 1.8, 0.1, 0.3, 0.5, 0.2, 0, &x, NULL);  // prediction needs 1 s of track first
    CHECK(c.cx > x, "fast subject: the crop leads (%f vs %f)", c.cx, x);

    // standing still with tracker noise: the camera does not twitch
    luma_follow_reset(&c, 0.5);
    luma_track_reset(&k);
    double jitter = 0;
    run_follow(&c, &k, 10, 4, 0.5, 0, 0.5, 0.3, 0.004, NULL, &jitter);
    CHECK(jitter < 0.002, "no twitching on a still subject (max step %f)", jitter);
    CHECK(c.hint_x == 0, "no pan hint");

    // heading out of the right edge: ask the user to pan right
    luma_follow_reset(&c, 0.5);
    luma_track_reset(&k);
    run_follow(&c, &k, 20, 1.6, 0.7, 0.18, 0.5, 0.2, 0, &x, NULL);
    CHECK(c.hint_x == 1, "pan right hint near the edge (x %f)", x);

    // lost: hold for a second, then widen to the whole frame
    double f0 = c.f;
    for (double t = 21.7; t < 22.5; t += 1.0 / 30) luma_follow_step(&c, 0, NULL, pred, sigma, 9.0 / 16.0, t);
    CHECK(fabs(c.f - f0) < 0.05, "holds right after losing the subject");
    for (double t = 22.5; t < 30; t += 1.0 / 30) luma_follow_step(&c, 0, NULL, pred, sigma, 9.0 / 16.0, t);
    CHECK(c.f > 0.97, "widens to the whole frame after a while (%f)", c.f);
}

static void test_compose(void) {
    luma_compose_crop c[LUMA_COMPOSE_MAX];
    luma_box person = {0.6, 0.55, 0.12, 0.3};
    int n = luma_compose_candidates(&person, c);
    CHECK(n >= 6, "several candidates (%d)", n);
    int thirds = 0;
    for (int i = 0; i < n; i++) {
        double h = c[i].f / 2;
        CHECK(c[i].cx - h >= -1e-9 && c[i].cx + h <= 1 + 1e-9 && c[i].cy - h >= -1e-9 && c[i].cy + h <= 1 + 1e-9,
              "crop inside the frame");
        CHECK(person.x - person.w / 2 >= c[i].cx - h - 1e-6 && person.x + person.w / 2 <= c[i].cx + h + 1e-6,
              "object whole in the crop");
        double ox = c[i].cx - h + c[i].u * c[i].f;
        CHECK(fabs(ox - person.x) < 1e-9, "u maps back to the object");
        if (fabs(c[i].u - 1.0 / 3.0) < 0.02 || fabs(c[i].u - 2.0 / 3.0) < 0.02) thirds++;
        CHECK(c[i].v < 0.5, "a tall subject sits a little high (%f)", c[i].v);
    }
    CHECK(thirds >= 2, "rule-of-thirds placements offered (%d)", thirds);
    luma_box big = {0.5, 0.5, 0.8, 0.9};
    n = luma_compose_candidates(&big, c);
    CHECK(n >= 1 && c[0].f == 1.0, "an object filling the frame: only the full frame");
    luma_compose_crop tight = {0.5, 0.5, 0.2, 0.5, 0.5}, normal = {0.5, 0.5, 0.6, 0.5, 0.5};
    CHECK(luma_compose_score(0.5, &tight) < luma_compose_score(0.5, &normal), "tight crops cost detail");
    int tx, ty;
    luma_box at = {0.5, 0.5, 0.1, 0.1};
    CHECK(!luma_compose_guide(&at, 1.0 / 3.0, 0.5, &tx, &ty) && tx == 1 && ty == 0,
          "object must go left in the picture: turn right (%d)", tx);
    CHECK(!luma_compose_guide(&at, 0.7, 0.3, &tx, &ty) && tx == -1 && ty == 1, "go right and up in the picture: turn left, tilt down");
    CHECK(luma_compose_guide(&at, 0.52, 0.48, &tx, &ty) && tx == 0 && ty == 0, "close enough: done");
}

int main(void) {
    test_interval();
    test_live_slots();
    test_breaker();
    test_tracker();
    test_fusion();
    test_faces();
    test_lens();
    test_follow();
    test_compose();
    if (failures) {
        fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    puts("policy tests passed");
    return 0;
}
