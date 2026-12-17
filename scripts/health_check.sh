#!/bin/bash
# Pre-presentation health check (demo, 2026-12-17): prints PASS or FAIL per item and exits 1 when one fails.
R=~/AssemblyVision; fail=0
ok() { echo "PASS  $1"; }
bad() { echo "FAIL  $1"; fail=1; }
c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/config)
[ "$c" = 401 ] || [ "$c" = 200 ] && ok "app answers on port 7860 (HTTP $c)" || bad "app does not answer on port 7860 (HTTP $c): run scripts/demo_start.sh"
c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/)
[ "$c" = 200 ] && ok "login page loads" || bad "login page (HTTP $c)"
w=$R/logs/live_warm_7860.json
if [ -f "$w" ] && grep -q '"ok": true' "$w"; then ok "live pose model loaded and warmed ($(python3 -c "import json;print(json.load(open('$w'))['utc'])"))"
else bad "live pose model not warmed yet: $(cat "$w" 2>/dev/null || echo 'no status file') (wait 30 s after a start)"; fi
for g in 0 1; do
    free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
    [ -n "$free" ] && [ "$free" -gt 2000 ] && ok "GPU$g free memory ${free} MB" || bad "GPU$g free memory ${free:-unknown} MB (need over 2000)"
done
others=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -iv "python\|llama" | grep -iv "^$")
[ -z "$others" ] && ok "no other program on the GPUs" || bad "other GPU programs: $others"
d=$(df -BG --output=avail ~ | tail -1 | tr -dc 0-9)
[ "$d" -gt 20 ] && ok "disk ${d} GB free" || bad "disk only ${d} GB free"
if [ -f $R/logs/app_7860.log ]; then
    n=$(tail -n 400 $R/logs/app_7860.log | grep -c Traceback)
    [ "$n" = 0 ] && ok "no traceback in the last 400 log lines" || bad "$n tracebacks in the last 400 lines of logs/app_7860.log"
fi
tmux has-session -t av 2>/dev/null && ok "tmux session av exists" || bad "no tmux session av (run scripts/demo_start.sh)"
[ $fail = 0 ] && echo "ALL PASS: ready" || echo "SOMETHING FAILED: see above"
exit $fail
