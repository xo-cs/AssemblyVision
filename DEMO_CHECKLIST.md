# Demo checklist (final presentation, 2026-12-17)

## Start

On the server (in any terminal of the qisens account):

```
bash ~/AssemblyVision/scripts/demo_start.sh
```

It (re)starts the app in the tmux window `av:app` with an automatic restart after a crash
(`scripts/run_app_loop.sh`, output also in `logs/app_7860.log`) and waits until it answers. About 30 s after the start
the live pose model is loaded and warmed in the background (the health check says so). **Start the app at least 5
minutes before presenting**: in its first minutes it prepares the figures and reports of the listed runs in the
background, and a live session started then runs at a lower rate for about a minute.

## Open the app (laptop)

The camera only works on a secure page: `https` or `localhost`. Opening the app at the router or LAN address over plain
`http` (for example `http://192.168.0.171:7860`) shows the pages, but the browser blocks the camera; the Live page then
shows a grey notice and disables Start live. So for the demo, open it through an SSH tunnel:

```
ssh -L 7860:127.0.0.1:7860 qisens@<the address you always use for ssh>     (in the lab LAN: qisens@192.168.0.171)
```

Keep that terminal open, then open **http://127.0.0.1:7860** in **Google Chrome** (or Chromium or Edge) on the laptop
and log in. Allow the camera when Chrome asks (once per address).

## 2 minute check before presenting

1. `bash ~/AssemblyVision/scripts/health_check.sh` on the server: every line PASS, last line "ALL PASS: ready".
2. Laptop: tunnel open, http://127.0.0.1:7860, log in.
3. Live page: Start live. The camera preview appears at once, the overlay with the skeleton within about 1 s,
   the stats under it. Stop. (Clear empties the page; Start works again any number of times.)
4. Results: pick the run you will show; Overview, Phases and Report open at once (all prepared in advance).

**Order in the demo: show live mode before starting any new analysis.** A batch analysis (New analysis, or Analyse
recording) uses GPU1 for its VLM phase scores and the v2 measurements; while it runs, Start live answers "GPU 1 is used
by another live session or job" (AV-LIV-002). Wait until the analysis is done, then start live again.

## If live mode fails during the demo

- Overlay stays empty but the preview runs: press Stop, then Start live again (the page restarts the frame stream by
  itself within 2 s as well).
- Grey notice "The camera needs HTTPS or localhost": you opened the router address; use the tunnel address
  http://127.0.0.1:7860.
- "The browser did not allow the camera": click the camera icon in Chrome's address bar, allow, press Start live.
- "The camera is used by another program": close Zoom, Teams or the system camera app, press Start live.
- Still nothing: reload the page (the session continues or ends by itself after 2 minutes without frames), or show a
  finished run on Results instead (Overview with the overlay video, the comparison mode, the Report tab).
- The app does not answer: `bash ~/AssemblyVision/scripts/demo_start.sh` (about 30 s).

## Roll back all of today's changes

```
cd ~/AssemblyVision && git checkout demo-dec17-backup -- code && bash scripts/demo_start.sh
```

This puts the app code back to the state before today's fixes (branch `demo-dec17-backup`) and restarts it; the start
and health scripts stay. Undo the rollback with `git checkout HEAD -- code && bash scripts/demo_start.sh`.

## Measured on 2026-12-17 (public clip as fake camera, headless Chrome, test app on the same server)

| live mode | before today's fixes | after |
| --- | --- | --- |
| Start click to camera preview | 0.06 to 0.19 s | 0.06 to 0.16 s |
| Start click to first overlay (skeleton) | 3.6 to 10 s (10 s on the first Start after an app start) | 0.22 to 0.9 s (once 2.5 s) |
| processed frames per second | 25, 20 in the first seconds | 25 |
| server delay per frame p50 / p95 | 24 / 35 to 48 ms, 0.7 to 2.3 s spikes at each start | 24 / 33 to 41 ms |
| dropped frames per session | about 50 (the slow first frames) | 0 |
| overlay frames written to disk | every frame (WebP in data/public/tmp/gradio) | none (in memory JPEG) |
| 10 minute soak | | 25 fps, p95 35 to 56 ms, GPU memory flat (372 MB), threads flat |
| 20 Start, Stop, Clear cycles in a row | the second session got no frames (fixed on 12-05) | all 20 work, threads back to 29, GPU memory flat |
