// Shared by the LumaFix sources (MRC, -fno-objc-arc).
#pragma once

#import <Foundation/Foundation.h>
#import <os/log.h>
#import <mach-o/loader.h>

extern os_log_t gLumaLog;

/// The main executable's Mach-O header (its load address), NULL before LumaFix starts.
const struct mach_header *LumaAppHeader(void);

/// True when `returnAddress` lies in the main executable (the app's own code).
BOOL LumaCalledFromApp(const void *returnAddress);
#define FROM_APP LumaCalledFromApp(__builtin_return_address(0))

/// Replaces `sel` on exactly `cls` and returns the implementation to call through to.
IMP LumaHook(Class cls, SEL sel, IMP replacement);
