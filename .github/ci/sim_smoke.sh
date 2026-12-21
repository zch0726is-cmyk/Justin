#!/bin/bash
# Launch smoke test of the patched app in an arm64 iOS Simulator (no camera:
# this checks that the app starts with LumaFix injected and that the hooks
# install, not the capture path). Writes build/logs/sim_report.txt.
set -uo pipefail
report=build/logs/sim_report.txt
mkdir -p build/logs build/sim
: > "$report"

read -r runtime devtype < <(xcrun simctl list runtimes -j | python3 -c '
import json, sys
rs = [r for r in json.load(sys.stdin)["runtimes"]
      if r.get("platform") == "iOS" and r.get("isAvailable")
      and int(r["version"].split(".")[0]) >= 26]
rs.sort(key=lambda r: [int(x) for x in r["version"].split(".")])
if rs:
    phones = [d["identifier"] for d in rs[-1].get("supportedDeviceTypes", [])
              if d.get("productFamily") == "iPhone" or "iPhone" in d.get("name", "")]
    print(rs[-1]["identifier"], phones[-1] if phones else "")')
if [ -z "${runtime:-}" ] || [ -z "${devtype:-}" ]; then
  echo "skipped: no iOS 26+ simulator runtime with an iPhone device type (the app requires iOS 26)" | tee -a "$report"
  xcrun simctl list runtimes | tee -a "$report"
  exit 0
fi
echo "runtime: $runtime device: $devtype" | tee -a "$report"
udid=$(xcrun simctl create luma-smoke "$devtype" "$runtime")
xcrun simctl boot "$udid"
xcrun simctl bootstatus "$udid" -b > /dev/null

rm -rf build/sim/x && mkdir -p build/sim/x
unzip -q build/Luma-0.12.1-unsigned.ipa -d build/sim/x
app=build/sim/x/Payload/Luma.app
python3 ipa-patch/tools/make_sim_app.py "$app" | tee -a "$report"
cp build/LumaFix-sim.dylib "$app/Frameworks/LumaFix.dylib"
codesign -f -s - "$app/Frameworks/LumaFix.dylib"
codesign -f -s - "$app"
xcrun simctl install "$udid" "$app" 2>&1 | tee -a "$report"
start=$(date +%s)
# LUMAFIX_SELFTEST: LumaFix runs both models on a synthetic photo and logs the results.
# LUMAFIX_OPEN_FOLLOW: open the 跟拍 screen after 25 s, for the second screenshot.
launched=$(SIMCTL_CHILD_LUMAFIX_SELFTEST=1 SIMCTL_CHILD_LUMAFIX_OPEN_FOLLOW=25 xcrun simctl launch "$udid" com.example.LumaFrame 2>&1)
echo "$launched" | tee -a "$report"
# Simulator apps are host processes: the pid simctl prints is a host pid
# (launchctl list inside the simulator misses the app now and then).
pid=$(echo "$launched" | sed -n 's/.*: *\([0-9][0-9]*\)$/\1/p' | tail -1)
alive() { [ -n "$pid" ] && ps -p "$pid" > /dev/null 2>&1; }
for t in 5 10 20 32 40; do
  sleep $(( t - ($(date +%s) - start) > 0 ? t - ($(date +%s) - start) : 0 ))
  # What the screens look like (the camera is black in the simulator; the controls are not).
  [ "$t" = 10 ] && xcrun simctl io "$udid" screenshot build/logs/sim_screen.png > /dev/null 2>&1
  [ "$t" = 32 ] && xcrun simctl io "$udid" screenshot build/logs/sim_follow.png > /dev/null 2>&1
  if alive; then
    echo "t=${t}s: running, rss $(( $(ps -o rss= -p "$pid") / 1024 )) MB" >> "$report"
  else
    echo "t=${t}s: not running" >> "$report"
  fi
done
echo "--- Luma errors/faults" >> "$report"
xcrun simctl spawn "$udid" log show --last 3m --style compact \
  --predicate 'process == "Luma" AND (messageType == error OR messageType == fault)' 2>&1 | tail -25 >> "$report"
echo "--- termination" >> "$report"
xcrun simctl spawn "$udid" log show --last 3m --style compact \
  --predicate 'eventMessage CONTAINS[c] "LumaFrame" AND (eventMessage CONTAINS[c] "exit" OR eventMessage CONTAINS[c] "terminat" OR eventMessage CONTAINS[c] "crash" OR eventMessage CONTAINS[c] "jetsam")' 2>&1 | tail -15 >> "$report"
echo "--- LumaFix log" >> "$report"
xcrun simctl spawn "$udid" log show --last 3m --style compact \
  --predicate 'subsystem == "com.example.LumaFix"' 2>&1 | tail -80 >> "$report"
echo "--- process" >> "$report"
if alive; then
  echo "app still running after 40 s (pid $pid)" >> "$report"
else
  echo "app NOT running after 40 s" >> "$report"
fi
echo "--- crash reports" >> "$report"
crash=$(grep -l -s '"procName":"Luma"\|Luma.app' $(find ~/Library/Logs/DiagnosticReports -type f -mmin -5 2>/dev/null) | head -1)
if [ -n "$crash" ]; then echo "$crash" >> "$report"; head -c 6000 "$crash" >> "$report"; else echo "none" >> "$report"; fi
xcrun simctl shutdown "$udid" || true
xcrun simctl delete "$udid" || true
grep -E 'selftest|LumaFollow|LumaCompose|LumaLens|LumaFix active|still running|NOT running|t=[0-9]+s|crash|none$' "$report" \
  | sed -E 's/^.*\[com\.example\.LumaFix:fix\] //' > build/logs/sim_key.txt || true
cat "$report"
# The self-test logs FAILED when a model, the viewfinder path or the depth cache misbehaves.
if grep -q 'LumaFix selftest: .*FAILED\|LumaFix follow selftest: FAILED\|LumaFix compose selftest: FAILED\|LumaFix: LumaVision warm-up FAILED' "$report"; then
  echo "LumaFix self-test failed" >&2
  exit 1
fi
