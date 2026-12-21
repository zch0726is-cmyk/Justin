// LumaCompose: tap an object in the viewfinder to compose for it (see LumaCompose.m).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/// Watches taps on the app's viewfinder, keeps the guide overlay, and schedules the
/// self-test (LUMAFIX_SELFTEST=1).
void LCInstall(void);
/// Ends a tap-to-compose in progress (the 跟拍 screen opens, the app goes to the background).
void LCCancel(void);

#ifdef __cplusplus
}
#endif
