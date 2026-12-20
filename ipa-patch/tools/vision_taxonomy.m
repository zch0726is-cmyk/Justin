// macOS tool: runs the label rules over Vision's real classification
// taxonomy and prints what changes compared with 0.12's substring matching.
//   clang -fobjc-arc -framework Foundation -framework Vision \
//       -I ipa-patch/LumaFix ipa-patch/tools/vision_taxonomy.m ipa-patch/LumaFix/LumaLabels.c
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include "LumaLabels.h"

static const char *Name(LumaCategory c) {
    switch (c) {
        case LUMA_CAT_SCENERY: return "scenery";
        case LUMA_CAT_FOOD: return "food";
        case LUMA_CAT_CITY: return "city";
        default: return "-";
    }
}

int main(void) {
    @autoreleasepool {
        VNClassifyImageRequest *request = [[VNClassifyImageRequest alloc] init];
        NSError *error = nil;
        NSArray<NSString *> *ids = [request supportedIdentifiersAndReturnError:&error];
        if (!ids) {
            fprintf(stderr, "error: supportedIdentifiers: %s\n", error.description.UTF8String);
            return 1;
        }
        ids = [ids sortedArrayUsingSelector:@selector(compare:)];
        int changed = 0, keyword = 0, broken = 0;
        NSMutableString *changes = [NSMutableString string];
        NSMutableString *keywords = [NSMutableString string];
        for (NSString *ident in ids) {
            const char *s = ident.UTF8String;
            char canonical[256];
            luma_label_canonical(s, canonical, sizeof canonical);
            LumaCategory legacy = luma_legacy_category(s);
            LumaCategory now = luma_label_category(s);
            if (luma_legacy_category(canonical) != now) {
                broken++;
                printf("error: invariant: %s -> %s is %s for 0.12, want %s\n", s, canonical,
                       Name(luma_legacy_category(canonical)), Name(now));
            }
            if (legacy != now) {
                changed++;
                [changes appendFormat:@"%s: %s -> %s (as %s)\n", s, Name(legacy), Name(now), canonical];
            }
            if (now != LUMA_CAT_NONE) {
                keyword++;
                [keywords appendFormat:@"%s=%s ", s, Name(now)];
            }
        }
        printf("Vision taxonomy: %lu identifiers, %d keyword labels, %d changed vs 0.12, %d invariant failures\n",
               (unsigned long)ids.count, keyword, changed, broken);
        printf("\n[changed]\n%s", changes.UTF8String);
        printf("\n[keyword labels]\n%s\n", keywords.UTF8String);
        return broken ? 1 : 0;
    }
}
