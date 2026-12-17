#!/bin/bash
# One command start (demo, 2026-12-17): (re)starts the app in the tmux window av:app with automatic restart
# (scripts/run_app_loop.sh), then waits until it answers. Only the av:app window of this account is touched.
tmux has-session -t av 2>/dev/null || tmux new-session -d -s av -n app
tmux list-windows -t av -F '#W' | grep -qx app || tmux new-window -t av -n app
tmux send-keys -t av:app C-c; sleep 3; tmux send-keys -t av:app C-c; sleep 1
tmux send-keys -t av:app "bash ~/AssemblyVision/scripts/run_app_loop.sh" Enter
for i in $(seq 1 90); do
    c=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:7860/config)
    if [ "$c" = 401 ] || [ "$c" = 200 ]; then echo "app answers on port 7860 after $((2 * i)) s"; exit 0; fi
    sleep 2
done
echo "the app did not answer within 180 s: see tmux window av:app and logs/app_7860.log"; exit 1
