#define _POSIX_C_SOURCE 200809L
#include "LumaLabels.h"

#include <ctype.h>
#include <string.h>

// 0.12's keyword lists, in its checking order (binary @ 0x1000bf968,
// 0x1000bfa28, 0x1000bfaa8).
static const char *const kScenery[] = {"sea", "lake", "sky", "beach", "mountain", "water",
                                       "landscape", "forest", "plant", "flower", NULL};
static const char *const kFood[] = {"food", "dish", "fruit", "cake", "meal", "coffee", NULL};
static const char *const kCity[] = {"building", "architecture", "street", "city", NULL};

static const char *const *const kLists[] = {kScenery, kFood, kCity};

// Whole identifiers that need a specific meaning. The value must itself be
// matched by 0.12 to the intended category (checked by the unit tests).
typedef struct { const char *from; const char *to; } Override;
static const Override kOverrides[] = {
    // city / architecture that contain "sky" / "sea" / "water"
    {"skyscraper", "tall_building"},
    {"skyline", "cityscape"},
    {"water_tower", "tower_building"},
    {"computer_tower", "computer"},
    {"christmas_tree", "decoration"},
    // indoor / objects that contain scenery words
    {"houseplant", "potted_greenery"},
    {"potted_plant", "potted_greenery"},
    {"power_plant", "power_station"},
    {"watercraft", "boat"},
    {"water_bottle", "bottle"},
    {"water_polo", "pool_sport"},
    {"waterfowl", "bird"},
    {"seagull", "bird"},
    {"seal", "marine_mammal"},
    {"sea_lion", "marine_mammal"},
    {"seahorse", "marine_animal"},
    {"car_seat", "car_interior"},
    {"mountain_bike", "bicycle"},
    {"mountain_goat", "goat"},
    {"beachball", "ball"},
    {"beach_ball", "ball"},
    {"dishwasher", "kitchen_appliance"},
    {"satellite_dish", "antenna"},
    {"coffee_table", "low_table"},
    {"coffee_mug", "coffee"},
    {"street_sign", "street"},
    {"streetlight", "street"},
    // food that contains scenery words (scenery is checked first in 0.12)
    {"watermelon", "melon_fruit"},
    {"eggplant", "vegetable_food"},
    {"plantain", "banana_fruit"},
    {"cauliflower", "vegetable_food"},
    {"radish", "vegetable_food"},
    {"powerplant", "power_station"},
    {"electricity", "power_lines"},
    {"seafood", "food"},
    {"sea_urchin", "urchin_food"},
    {"flower_tea", "tea_meal"},
    {NULL, NULL},
};

// Whole-token synonyms 0.12 does not know, mapped to one of its keywords.
typedef struct { const char *token; const char *keyword; } Synonym;
static const Synonym kSynonyms[] = {
    {"ocean", "sea"}, {"coast", "beach"}, {"shore", "beach"}, {"seashore", "beach"},
    {"river", "water"}, {"waterfall", "water"}, {"pond", "lake"}, {"waterscape", "water"},
    {"hill", "mountain"}, {"cliff", "mountain"}, {"canyon", "mountain"}, {"valley", "landscape"},
    {"desert", "landscape"}, {"glacier", "mountain"}, {"volcano", "mountain"},
    {"field", "landscape"}, {"meadow", "landscape"}, {"grassland", "landscape"},
    {"jungle", "forest"}, {"rainforest", "forest"}, {"woodland", "forest"}, {"tree", "forest"},
    {"garden", "flower"}, {"blossom", "flower"}, {"sunset", "sky"}, {"sunrise", "sky"},
    {"cloud", "sky"}, {"clouds", "sky"},
    {"dessert", "cake"}, {"bread", "food"}, {"pizza", "food"}, {"sushi", "food"},
    {"salad", "food"}, {"soup", "food"}, {"burger", "food"}, {"hamburger", "food"},
    {"noodle", "food"}, {"noodles", "food"}, {"pasta", "food"}, {"sandwich", "food"},
    {"steak", "food"}, {"meat", "food"}, {"vegetable", "food"}, {"tea", "coffee"},
    {"drink", "coffee"}, {"beverage", "coffee"}, {"pastry", "cake"}, {"cookie", "cake"},
    {"dumpling", "food"}, {"rice", "food"}, {"baked_goods", "cake"},
    {"tower", "building"}, {"bridge", "architecture"}, {"downtown", "city"},
    {"cityscape", "city"}, {"alley", "street"}, {"road", "street"}, {"crosswalk", "street"},
    {"church", "architecture"}, {"temple", "architecture"}, {"castle", "architecture"},
    {"house", "building"}, {"facade", "architecture"},
    {NULL, NULL},
};

// Generic labels Vision emits for almost every outdoor frame.
static const char *const kGeneric[] = {"sky", "water", "plant", "landscape", "building", "city",
                                       "food", NULL};

static void lower_copy(const char *in, char *out, size_t n) {
    size_t i = 0;
    for (; in[i] && i + 1 < n; i++) out[i] = (char)tolower((unsigned char)in[i]);
    out[i] = 0;
}

static int in_list(const char *const *list, const char *s) {
    for (int i = 0; list[i]; i++)
        if (strcmp(list[i], s) == 0) return 1;
    return 0;
}

static LumaCategory keyword_category(const char *kw) {
    for (int c = 0; c < 3; c++)
        if (in_list(kLists[c], kw)) return (LumaCategory)(c + 1);
    return LUMA_CAT_NONE;
}

LumaCategory luma_legacy_category(const char *s) {
    char buf[256];
    lower_copy(s, buf, sizeof buf);
    for (int c = 0; c < 3; c++)
        for (int i = 0; kLists[c][i]; i++)
            if (strstr(buf, kLists[c][i])) return (LumaCategory)(c + 1);
    return LUMA_CAT_NONE;
}

static const char *override_for(const char *lower) {
    for (int i = 0; kOverrides[i].from; i++)
        if (strcmp(kOverrides[i].from, lower) == 0) return kOverrides[i].to;
    return NULL;
}

static const char *synonym_for(const char *token) {
    for (int i = 0; kSynonyms[i].token; i++)
        if (strcmp(kSynonyms[i].token, token) == 0) return kSynonyms[i].keyword;
    return NULL;
}

static const char *exact_keyword(const char *tok) {
    for (int c = 0; c < 3; c++)
        for (int i = 0; kLists[c][i]; i++)
            if (strcmp(kLists[c][i], tok) == 0) return kLists[c][i];
    return synonym_for(tok);
}

// Maps one token to a 0.12 keyword: itself, a synonym, or its singular
// ("flowers" → flower, "beaches" → beach, "cities" → city).
static const char *token_keyword(const char *tok) {
    const char *k = exact_keyword(tok);
    if (k) return k;
    size_t n = strlen(tok);
    char stem[64];
    if (n < 4 || n >= sizeof stem) return NULL;
    if (strcmp(tok + n - 3, "ies") == 0) {
        memcpy(stem, tok, n - 3);
        strcpy(stem + n - 3, "y");
        if ((k = exact_keyword(stem))) return k;
    }
    if (strcmp(tok + n - 2, "es") == 0) {
        memcpy(stem, tok, n - 2);
        stem[n - 2] = 0;
        if ((k = exact_keyword(stem))) return k;
    }
    if (tok[n - 1] == 's') {
        memcpy(stem, tok, n - 1);
        stem[n - 1] = 0;
        if ((k = exact_keyword(stem))) return k;
    }
    return NULL;
}

typedef struct {
    const char *keywords[8];
    int count;
} TokenHits;

static void collect(const char *lower, TokenHits *hits) {
    char buf[256];
    strncpy(buf, lower, sizeof buf - 1);
    buf[sizeof buf - 1] = 0;
    hits->count = 0;
    char *save = NULL;
    for (char *tok = strtok_r(buf, "_ -/,", &save); tok; tok = strtok_r(NULL, "_ -/,", &save)) {
        const char *kw = token_keyword(tok);
        if (kw && hits->count < 8) hits->keywords[hits->count++] = kw;
    }
}

// Keywords allowed to match as the tail of a compound ("cupcake" → cake,
// "wildflower" → flower). Short or ambiguous ones (sea, sky, city) are not.
static const char *const kSuffixable[] = {"lake", "beach", "mountain", "water", "landscape",
                                          "forest", "plant", "flower", "food", "dish", "fruit",
                                          "cake", "meal", "coffee", "building", "architecture",
                                          "street", NULL};

// The 0.12 keyword an identifier really denotes, or NULL. `lower` is the
// lowercased identifier with no override.
static const char *head_keyword(const char *lower) {
    const char *whole = token_keyword(lower);
    if (whole) return whole;
    TokenHits hits;
    collect(lower, &hits);
    // When tokens disagree, the last token is the head noun in Vision's
    // snake_case identifiers ("food_truck" → truck is not a keyword, so food).
    if (hits.count > 0) return hits.keywords[hits.count - 1];
    size_t n = strlen(lower);
    for (int i = 0; kSuffixable[i]; i++) {
        size_t k = strlen(kSuffixable[i]);
        if (n > k + 2 && strcmp(lower + n - k, kSuffixable[i]) == 0) return kSuffixable[i];
    }
    return NULL;
}

LumaCategory luma_label_category(const char *identifier) {
    char lower[256];
    lower_copy(identifier, lower, sizeof lower);
    const char *ov = override_for(lower);
    if (ov) return luma_legacy_category(ov);
    const char *kw = head_keyword(lower);
    return kw ? keyword_category(kw) : LUMA_CAT_NONE;
}

double luma_label_weight(const char *identifier) {
    char lower[256];
    lower_copy(identifier, lower, sizeof lower);
    return in_list(kGeneric, lower) ? 0.6 : 1.0;
}

// Breaks every keyword substring by inserting '|' after its first letter, so
// "car_seat" → "car_s|eat". Loops until nothing matches.
static void neutralise(char *s, size_t n) {
    for (int guard = 0; guard < 16; guard++) {
        char *hit = NULL;
        for (int c = 0; c < 3 && !hit; c++)
            for (int i = 0; kLists[c][i] && !hit; i++) hit = strstr(s, kLists[c][i]);
        if (!hit) return;
        size_t len = strlen(s);
        if (len + 2 > n) {  // no room: drop the identifier entirely
            s[0] = 0;
            return;
        }
        memmove(hit + 2, hit + 1, len - (size_t)(hit - s));
        hit[1] = '|';
    }
}

int luma_label_canonical(const char *identifier, char *out, size_t outSize) {
    if (outSize == 0) return 0;
    char lower[256];
    lower_copy(identifier, lower, sizeof lower);
    const char *ov = override_for(lower);
    const char *kw = ov ? ov : head_keyword(lower);
    strncpy(out, kw ? kw : lower, outSize - 1);
    out[outSize - 1] = 0;
    if (!kw) neutralise(out, outSize);
    return strcmp(out, identifier) != 0;
}
