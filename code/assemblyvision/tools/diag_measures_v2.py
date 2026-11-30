"""Diagnostics of the measurements v2 on the dev labels (rule amendment 1). CPU; prints counts only.

    source ~/AssemblyVision/av.sh && cd ~/AssemblyVision/code
    python -m assemblyvision.tools.diag_measures_v2 --run RUN_DIR [--set dev]

Reads <run>/measures_v2.json and the label files of the set. Prints no image, no frame number, no file name of a frame
and no label time: per class detection counts, holding episodes and candidate counts inside the events clip of the set,
for every mark the signed distance in seconds to the nearest candidate of its kind before and after the check, the
confusion counts of gaze (6 by 6) and both hands (3 by 3) against the frame labels, and the stage's time split. It is not
a dev score and is not counted.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .. import validation_labels as L
from ..config import Config
from ..storage.files import run_source
from .score_measurements import SETS

KIND = {"tool pickup": "pickup", "object placement": "placement"}
NO_ANSWER = "no answer"


def nearest(t: float, times: list[float]) -> str:
    if not times:
        return "none"
    d = min((x - t for x in times), key=abs)
    return f"{d:+.1f} s"


def confusion(pairs: list[tuple[str, str]], rows: list[str], cols: list[str]) -> list[str]:
    c = Counter(pairs)
    head = "label / v2"
    w = max(len(x) for x in rows + [head]) + 1
    short = [x.split(" (")[0][:12] for x in cols]
    out = [head.ljust(w) + "".join(f"{x:>14}" for x in short)]
    for r in rows:
        out.append(f"{r:<{w}}" + "".join(f"{c[(r, x)]:>14}" for x in cols))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m assemblyvision.tools.diag_measures_v2")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--set", dest="label_set", choices=tuple(SETS), default="dev")
    a = p.parse_args(argv)
    _, root = run_source(a.run, Config.load()["paths"])
    rec = json.loads((root / "measures_v2.json").read_text())
    frames_task, events_task = SETS[a.label_set]
    base = root.parent.parent / "validation" / "labels" / root.name
    P = print
    tm = rec.get("timing", {})
    P(f"# measures_v2 diagnostics ({a.label_set} labels), made {rec['created_utc']}")
    P(f"time split: stage {tm.get('total_s')} s for {rec.get('video_s')} s of video; decode {tm.get('decode_s', '-')} s, "
      f"OWLv2 {tm.get('owl_s', '-')} s on {tm.get('owl_samples', '-')} of {tm.get('owl_samples_all', '-')} samples, VLM busy "
      f"{tm.get('vlm_busy_s', tm.get('vlm_after_decode_s', '-'))} s, VLM server start {tm.get('vlm_server_s')} s "
      f"(older files: decode and OWLv2 {tm.get('decode_and_owl_s', '-')} s together)")
    win = L.gt_items(events_task, root.name, root)[0][0]
    a0, a1 = float(win["time_s"]), float(win["end_s"])
    inside = lambda t: a0 <= t <= a1
    P(f"\n## events clip ({a1 - a0:.0f} s)")
    det = [d for d in rec.get("detections", []) if inside(d[0])]
    if "detections" in rec:
        thr = float(rec["settings"]["owl_threshold"])
        c_all = Counter(d[2] for d in det)
        c_thr = Counter(d[2] for d in det if d[3] >= thr)
        P(f"OWLv2 detections per class in the clip (score >= {thr}; all stored):")
        for n, k in sorted(c_all.items(), key=lambda x: -x[1]):
            P(f"  {n:<16} {c_thr.get(n, 0):>6} {k:>6}")
        if not c_all:
            P("  none")
    else:
        P("OWLv2 detections: not stored in this file (made before amendment 1; recompute to see them)")
    variants = (rec.get("variants") or {}).get("tools") or {
        "current": {"candidates": rec["candidates"], "events": rec["events"], "candidate_events": rec["candidate_events"]}}
    marks = []
    for f in sorted((base / events_task).glob("*.csv")):
        marks += [(f.stem, r["kind"], float(r["time_s"])) for r in L.read(f) if r["kind"] in KIND]
    for name, v in variants.items():
        ce = [e for e in v["candidate_events"] if inside(e["t_s"])]
        ev = [e for e in v["events"] if inside(e["t_s"])]
        hold = [h for h in v.get("holdings", []) if inside(h["start_s"]) or inside(h["end_s"])]
        P(f"\n### tool variant {name}" + (f" (threshold {v['threshold']}, check {v['check']})" if "threshold" in v else ""))
        P(f"held episodes in the clip: {len(hold) if 'holdings' in v else 'not stored'}; candidates: "
          f"{Counter(e['kind'] for e in ce)}; after the check: {Counter(e['kind'] for e in ev)}; VLM answers: "
          f"{Counter(e.get('vlm', 'no check') for e in ce)}")
        P(f"{'mark':<6} {'kind':<17} {'nearest candidate':>18} {'nearest after check':>20}")
        for i, (user, kind, t) in enumerate(marks):
            k = KIND[kind]
            P(f"{i + 1:<6} {kind:<17} {nearest(t, [e['t_s'] for e in ce if e['kind'] == k]):>18} "
              f"{nearest(t, [e['t_s'] for e in ev if e['kind'] == k]):>20}")
        if not marks:
            P("no marks in the events labels")
    rows = []
    for f in sorted((base / frames_task).glob("*.csv")):
        rows += L.read(f)
    gh = (rec.get("variants") or {}).get("gaze_hands") or {"d_current": rec["frames"]}
    for name, ans in gh.items():
        by = {int(r["frame"]): r for r in ans}
        g = [(r["gaze"], (by.get(int(r["frame"])) or {}).get("gaze") or NO_ANSWER) for r in rows]
        h = [(r["hands"], (by.get(int(r["frame"])) or {}).get("both_hands") or NO_ANSWER) for r in rows]
        P(f"\n## {name}: #10 gaze, {len(rows)} labels (rows: label, columns: v2 answer)")
        for x in confusion(g, L.GAZE2, L.GAZE2 + [NO_ANSWER, "facing the camera"]):
            P(x)
        P(f"\n## {name}: #9 both hands")
        for x in confusion(h, L.HANDS, L.HANDS + [NO_ANSWER]):
            P(x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
