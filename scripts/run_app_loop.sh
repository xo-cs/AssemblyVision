#!/bin/bash
# The app with an automatic restart after a crash (demo, 2026-12-17). Ctrl-C stops it for good (exit code 130).
# Output also goes to logs/app_7860.log. Started by scripts/demo_start.sh in the tmux window av:app.
source ~/AssemblyVision/av.sh
cd ~/AssemblyVision/code || exit 1
while true; do
    echo "$(date '+%F %T') starting the app on port 7860" | tee -a ../logs/app_7860.log
    python -m assemblyvision.ui.app --sources qisens,public --host 0.0.0.0 --port 7860 2>&1 | tee -a ../logs/app_7860.log
    code=${PIPESTATUS[0]}
    if [ "$code" = 130 ] || [ "$code" = 0 ]; then
        echo "$(date '+%F %T') app stopped (exit $code)" | tee -a ../logs/app_7860.log
        break
    fi
    echo "$(date '+%F %T') app exited with $code, restarting in 3 s" | tee -a ../logs/app_7860.log
    sleep 3
done
