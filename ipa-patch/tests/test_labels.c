// cc -std=c11 -Wall -Wextra -I../LumaFix ../LumaFix/LumaLabels.c test_labels.c -o /tmp/t && /tmp/t
#include "LumaLabels.h"

#include <stdio.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            failures++;                          \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);        \
            fputc('\n', stderr);                 \
        }                                        \
    } while (0)

static const char *canon(const char *id) {
    static char buf[256];
    luma_label_canonical(id, buf, sizeof buf);
    return buf;
}

// The defining property: what 0.12 would conclude from our rewrite equals
// our whole-token category.
static void expect(const char *id, LumaCategory want) {
    LumaCategory got = luma_label_category(id);
    CHECK(got == want, "%s: category %d, want %d", id, got, want);
    const char *c = canon(id);
    CHECK(luma_legacy_category(c) == want, "%s → \"%s\": legacy %d, want %d", id, c,
          luma_legacy_category(c), want);
}

int main(void) {
    // 0.12 bugs reproduced.
    CHECK(luma_legacy_category("skyscraper") == LUMA_CAT_SCENERY, "legacy skyscraper");
    CHECK(luma_legacy_category("houseplant") == LUMA_CAT_SCENERY, "legacy houseplant");
    CHECK(luma_legacy_category("watermelon") == LUMA_CAT_SCENERY, "legacy watermelon");

    expect("skyscraper", LUMA_CAT_CITY);
    expect("skyline", LUMA_CAT_CITY);
    expect("houseplant", LUMA_CAT_NONE);
    expect("power_plant", LUMA_CAT_NONE);
    expect("watercraft", LUMA_CAT_NONE);
    expect("watermelon", LUMA_CAT_FOOD);
    expect("car_seat", LUMA_CAT_NONE);
    expect("seashell", LUMA_CAT_NONE);
    expect("dishwasher", LUMA_CAT_NONE);
    expect("coffee_table", LUMA_CAT_NONE);
    expect("skydiving", LUMA_CAT_NONE);
    expect("sea", LUMA_CAT_SCENERY);
    expect("beaches", LUMA_CAT_SCENERY);
    expect("ocean", LUMA_CAT_SCENERY);
    expect("water_body", LUMA_CAT_SCENERY);
    expect("waterfall", LUMA_CAT_SCENERY);
    expect("flowers", LUMA_CAT_SCENERY);
    expect("food", LUMA_CAT_FOOD);
    expect("cupcake", LUMA_CAT_FOOD);
    expect("pizza", LUMA_CAT_FOOD);
    expect("baked_goods", LUMA_CAT_FOOD);
    expect("cities", LUMA_CAT_CITY);
    expect("street_sign", LUMA_CAT_CITY);
    expect("bridge", LUMA_CAT_CITY);
    expect("people", LUMA_CAT_NONE);
    expect("husky", LUMA_CAT_NONE);
    expect("computer_tower", LUMA_CAT_NONE);
    expect("clock_tower", LUMA_CAT_CITY);
    expect("outdoor", LUMA_CAT_NONE);

    CHECK(strcmp(canon("beaches"), "beach") == 0, "beaches → %s", canon("beaches"));
    CHECK(strcmp(canon("people"), "people") == 0, "people unchanged → %s", canon("people"));
    CHECK(luma_label_weight("sky") < luma_label_weight("beach"), "generic weight");

    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    puts("labels: all checks passed");
    return 0;
}
