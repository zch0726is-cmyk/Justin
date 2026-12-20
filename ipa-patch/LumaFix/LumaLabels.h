// Label normalisation for Luma 0.12's scene keyword matcher.
//
// 0.12 joins the Vision classification identifiers into one lowercased string
// and tests `contains("sky")`, `contains("plant")`, ... in a fixed order
// (scenery → food → city). Substrings therefore misfire ("skyscraper" → sky,
// "houseplant" → plant, "watermelon" → water). These helpers rewrite each
// identifier so that the old substring matcher only fires on whole-token
// matches, and classify identifiers so the caller can drop the losing group.
//
// Pure C, no Apple frameworks: unit-tested on Linux (tests/test_labels.c) and
// linked into LumaFix.dylib.
#ifndef LUMA_LABELS_H
#define LUMA_LABELS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LUMA_CAT_NONE = 0,
    LUMA_CAT_SCENERY = 1,
    LUMA_CAT_FOOD = 2,
    LUMA_CAT_CITY = 3,
} LumaCategory;

/// Category 0.12 would assign to a (lowercased) string: first keyword list
/// with any substring hit, in 0.12's order. Used to check our rewrites.
LumaCategory luma_legacy_category(const char *s);

/// Category of one Vision identifier judged by whole tokens and synonyms.
LumaCategory luma_label_category(const char *identifier);

/// Weight of an identifier within its category (generic labels such as
/// "sky" or "water" count less than specific ones such as "beach").
double luma_label_weight(const char *identifier);

/// Writes an identifier that 0.12's substring matcher maps to exactly
/// `luma_label_category(identifier)`. Always NUL-terminates `out`.
/// Returns 1 if the result differs from the input, 0 otherwise.
int luma_label_canonical(const char *identifier, char *out, size_t outSize);

#ifdef __cplusplus
}
#endif

#endif
