#!/bin/bash
# Launch smoke test of the patched app in an arm64 iOS Simulator (no camera:
# this checks that the app starts with LumaFix injected and that the hooks
# install, not the capture path). Writes build/logs/sim_report.txt.
set -uo pipefail
report=build/logs/sim_report.txt
mkdir -p build/logs build/sim
: > "$report"

runtime=$(xcrun simctl list runtimes -j | python3 -c '
import json, sys
rs = [r for r in json.load(sys.stdin)["runtimes"]
      if r.get("platform") == "iOS" and r.get("isAvailable")
      and int(r["version"].split(".")[0]) >= 26]
rs.sort(key=lambda r: [int(x) for x in r["version"].split(".")])
print(rs[-1]["identifier"] if rs else "")')
if [ -z "$runtime" ]; then
  echo "skipped: no iOS 26+ simulator runtime on this runner (the app requires iOS 26)" | tee -a "$report"
  xcrun simctl list runtimes | tee -a "$report"
  exit 0
fi
devtype=$(xcrun simctl list devicetypes -j | python3 -c '
import json, sys
ds = [d["identifier"] for d in json.load(sys.stdin)["devicetypes"] if "iPhone" in d["name"]]
print(ds[-1])')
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
xcrun simctl launch "$udid" com.example.LumaFrame 2>&1 | tee -a "$report"
sleep 20
echo "--- LumaFix log" >> "$report"
xcrun simctl spawn "$udid" log show --last 3m --style compact \
  --predicate 'subsystem == "com.example.LumaFix"' 2>&1 | tail -20 >> "$report"
echo "--- process" >> "$report"
if xcrun simctl spawn "$udid" launchctl list | grep -q 'com.example.LumaFrame'; then
  echo "app still running after 20 s" >> "$report"
else
  echo "app NOT running after 20 s" >> "$report"
fi
echo "--- crash reports" >> "$report"
ls -t ~/Library/Logs/DiagnosticReports 2>/dev/null | grep -i luma | head -3 >> "$report"
crash=$(ls -t ~/Library/Logs/DiagnosticReports/Luma* 2>/dev/null | head -1)
[ -n "$crash" ] && head -60 "$crash" >> "$report"
xcrun simctl shutdown "$udid" || true
xcrun simctl delete "$udid" || true
cat "$report"
