// LumaFollow: the 跟拍 (tracking shot) mode (see LumaFollow.m).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/// Adds the 跟拍 entry button when the app's scene becomes active, and schedules the
/// self-test (LUMAFIX_SELFTEST=1) and the CI screenshot path (LUMAFIX_OPEN_FOLLOW=<seconds>).
void LFInstall(void);

#ifdef __cplusplus
}
#endif
