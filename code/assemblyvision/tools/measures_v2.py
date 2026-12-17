"""The measures_v2 stage (Week 13, experiments/w13-measurements-v2/rule.md): #7 to #10 of a finished run, on GPU1.

    source ~/AssemblyVision/av.sh && cd ~/AssemblyVision/code
    python -m assemblyvision.tools.measures_v2 --run RUN_DIR [--gpu 1] [--force]

One decoding pass over the run video (ffmpeg, in memory) feeds two jobs that share the GPU and run side by side:
- OWLv2: tool and part boxes in a crop around the tracked worker's hands at owl_fps; then the holding and event logic of
  analysis/measures_v2.py; then the VLM check of each candidate event (hand crops over about 1 s around it);
- the VLM (llama-server, Qwen3 VL 8B): gaze and both hands at vlm_fps and at every frame of the frame label tasks (their
  frame numbers are drawn without labels, so the scorer finds the system's answer at exactly the labelled frame).
"cannot see" falls back to the v1 keypoint answer. Writes <run>/measures_v2.json in the run's own data area; the
llama-server log of a QiSens run stays in its run folder. No frame is written to disk or leaves the server.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..errors import AvError
from ..storage.files import REPO_ROOT, run_source, utc_now

OUT = "measures_v2.json"
RUNNING = "measures_v2.running"
VERSION = "v2"
CHECK_DT = (-0.4, -0.2, 0.2, 0.4)        # the hand crops the VLM sees around a candidate event (s; OWLv2 samples)


def hands_box(xy: np.ndarray, valid: np.ndarray, torso: float, margin: float, w: int, h: int):
    """The box around the visible wrists, grown by margin torso lengths, clipped; None if no wrist or too small."""
    from ..analysis.motion import L_WRI, R_WRI
    pts = [xy[j] for j in (L_WRI, R_WRI) if valid[j] and np.isfinite(xy[j]).all()]
    if not pts or not torso:
        return None
    p = np.asarray(pts, float)
    pad = margin * torso
    x0, y0 = p.min(0) - pad
    x1, y1 = p.max(0) + pad
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    return (x0, y0, x1, y1) if x1 - x0 >= 16 and y1 - y0 >= 16 else None


def subject_crop(img: np.ndarray, box, pad: float = 0.2):
    if box is None:
        return None
    x0, y0, x1, y1 = [float(v) for v in box]
    dx, dy = pad * (x1 - x0), pad * (y1 - y0)
    h, w = img.shape[:2]
    a, b, c, d = max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(w, int(x1 + dx)), min(h, int(y1 + dy))
    return img[b:d, a:c] if c - a >= 16 and d - b >= 16 else None


def frames_of(video: Path, wanted: list[int], w: int, h: int, step: int):
    """Yields (frame number, RGB array) of the wanted frames in one ffmpeg pass (every step-th frame plus the others)."""
    extra = [f for f in wanted if f % step]
    expr = f"not(mod(n\\,{step}))" + "".join(f"+eq(n\\,{f})" for f in extra)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-vf", f"select={expr}", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    order = sorted(wanted)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n, got = w * h * 3, 0
    try:
        for f in order:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            got += 1
            yield f, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if order and got < 0.95 * len(order):         # a decoding failure must not look like a video without events
            raise RuntimeError(f"ffmpeg gave {got} of {len(order)} frames of {video.name}")
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


class Owl:
    def __init__(self, s: dict, names: list[str], device: str):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        path = REPO_ROOT / "models" / s["owl_model"]
        self.torch, self.device, self.names, self.thr = torch, device, names, float(s["owl_threshold"])
        self.proc = Owlv2Processor.from_pretrained(path, local_files_only=True)
        self.model = Owlv2ForObjectDetection.from_pretrained(path, local_files_only=True).to(device).eval()
        self.queries = [f"a photo of a {n}" for n in names]

    def detect(self, crops: list[np.ndarray]) -> list[list[tuple[str, list[float], float]]]:
        """Per crop: [(name, box xyxy in crop pixels, score)] at or above the threshold."""
        torch = self.torch
        inp = self.proc(text=[self.queries] * len(crops), images=[np.ascontiguousarray(c) for c in crops],
                        return_tensors="pt").to(self.device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")):
            out = self.model(**inp)
        sizes = [(max(c.shape[:2]), max(c.shape[:2])) for c in crops]      # OWLv2 pads each crop to a square
        res = self.proc.post_process_grounded_object_detection(out, threshold=self.thr, target_sizes=sizes)
        return [[(self.names[int(l)], [float(v) for v in b], float(sc))
                 for b, sc, l in zip(r["boxes"].float().cpu(), r["scores"].float().cpu(), r["labels"].cpu())] for r in res]


def label_frames(root: Path) -> list[int]:
    """The frame numbers of the frame label tasks of this run (drawn without labels): dev "frames" and, after the tag,
    the held out "frames_v2"."""
    from .. import validation_labels as L
    out = []
    for task in ("frames", *(("frames_v2",) if L.held_out_open() else ())):
        try:
            out += [it["frame"] for it in L.gt_items(task, root.name, root)[0]]
        except (OSError, KeyError, ValueError, AvError):   # no steps.csv yet (the stage starts after tracking)
            pass
    return sorted(set(out))


def answers_with_fallback(want, answers, F, fps, m_cfg, gaze_work):
    from .score_measurements import system_gaze2, system_hands2
    rows = []
    for f in want:
        r = answers.get(f, {})
        g, h = r.get("gaze"), r.get("both_hands")
        row = {"frame": int(f), "t_s": round(f / fps, 3), "gaze": g, "gaze_source": "vlm", "both_hands": h, "hands_source": "vlm"}
        if g in (None, "cannot see"):
            row["gaze"], row["gaze_source"] = system_gaze2(F, f, m_cfg), "keypoints (v1)"
        if h in (None, "cannot see"):
            row["both_hands"], row["hands_source"] = system_hands2(F, f, fps, m_cfg), "keypoints (v1)"
        rows.append(row)
    return rows


def shares(root: Path, frames: list[dict], events: list[dict], gaze_work: str) -> list[dict]:
    from ..evaluation.steps_io import read_steps_csv
    out = []
    for st in read_steps_csv(root / "steps.csv") if (root / "steps.csv").is_file() else []:
        if st.label == "other":
            continue
        rows = [r for r in frames if st.start_s <= r["t_s"] < st.end_s and r.get("grid", True)]
        g = [r["gaze"] for r in rows if r["gaze"] not in (None, "cannot see")]
        h = [r["both_hands"] for r in rows if r["both_hands"] in ("yes", "no")]
        inside = [e for e in events if st.start_s <= e["t_s"] < st.end_s]
        out.append({"phase": st.label, "start_s": round(st.start_s, 2), "end_s": round(st.end_s, 2),
                    "gaze_work_share": round(sum(x == gaze_work for x in g) / len(g), 3) if g else None, "gaze_answers": len(g),
                    "both_hands_share": round(sum(x == "yes" for x in h) / len(h), 3) if h else None, "hands_answers": len(h),
                    "pickups": sum(e["kind"] == "pickup" for e in inside), "placements": sum(e["kind"] == "placement" for e in inside)})
    return out


def moving_frames(F, fps: float, n_frames: int, thr: float, win_s: float) -> np.ndarray:
    """Per run frame: a wrist of the subject moves at or above thr (torso lengths/s, relative to the hip) within win_s."""
    from ..analysis.motion import wrist_speeds
    mv = np.zeros(n_frames + 1, bool)
    for sub in F.subjects:
        if not sub.cs.torso:
            continue
        l, r = wrist_speeds(sub.cs.xy, sub.cs.valid, sub.cs.torso, fps)
        fast = (np.nan_to_num(l, nan=-1) >= thr) | (np.nan_to_num(r, nan=-1) >= thr)
        fr = np.asarray(sub.cs.frame_idx, np.int64)
        ok = (fr >= 0) & (fr <= n_frames)
        mv[fr[ok & fast]] = True
    w = int(round(win_s * fps))
    if w > 0:                                          # dilate by the window
        c = np.convolve(mv.astype(np.int32), np.ones(2 * w + 1, np.int32), mode="same")
        mv = c > 0
    return mv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m assemblyvision.tools.measures_v2")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gpu", type=int)
    p.add_argument("--port", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--variants", action="store_true", help="also the dev score 2 variants (a) to (f) of rule amendment 1")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting of configs/measures_v2.toml for this run (stored in the result)")
    a = p.parse_args(argv)
    from ..analysis import measures_v2 as M
    s = M.settings()
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in s:
            p.error(f"unknown setting {k!r}")
        s[k] = type(s[k])(v) if not isinstance(s[k], bool) else v.lower() in ("1", "true", "yes")
    gpu = s["gpu"] if a.gpu is None else a.gpu
    os.environ.update(XDG_CONFIG_HOME=str(REPO_ROOT / ".config"), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      CUDA_VISIBLE_DEVICES=str(gpu),           # before torch starts: OWLv2 sees only this GPU
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")          # the local weights only, no network
    import queue
    from ..analysis import vlm as V
    from ..analysis.motion import L_WRI, R_WRI
    from ..analysis.siglip import subject_boxes
    from ..config import Config
    from .run_pose import stored_config
    from .score_measurements import Frames
    from .visual_embed import take_lock
    source, root = run_source(a.run, Config.load()["paths"])
    out = root / OUT
    if out.is_file() and not a.force:
        print(f"measures_v2: {out.name} exists (use --force)")
        return 0
    port = s["vlm_port"] if a.port is None else a.port
    m = json.loads((root / "manifest.json").read_text())
    cfg = Config.load(overrides=stored_config(m))
    cfr = m["ingest"]["cfr"]
    fps, W, H = float(cfr["fps"]), int(cfr["width"]), int(cfr["height"])
    video = root / cfr["path"]
    F = Frames(root, m, cfg)
    boxes = subject_boxes(m, root)
    tools, parts = M.vocabulary()
    px, full_px, slots = int(s["vlm_px"]), int(s["vlm_full_px"]), int(s["vlm_slots"])
    thr_main = float(s["owl_threshold"])
    thr_run = min(thr_main, float(s["owl_threshold_lower"])) if a.variants else thr_main
    owl_step = max(1, int(round(fps / float(s["owl_fps"]))))
    vlm_step = max(1, int(round(fps / float(s["vlm_fps"]))))
    n_frames = int(round(float(cfr["duration_s"]) * fps))
    labels = [f for f in label_frames(root) if f in boxes]
    vlm_want = sorted({f for f in range(0, n_frames, vlm_step) if f in boxes} | set(labels))   # labelled frames always
    owl_want = [f for f in range(0, n_frames, owl_step) if F.at(f) is not None]
    moving = moving_frames(F, fps, n_frames, float(s["owl_move_torso_s"]), float(s["owl_move_window_s"]))
    (root / RUNNING).write_text(utc_now())
    lock = take_lock(gpu)
    log = root / "measures_v2_server.log" if source == "qisens" else REPO_ROOT / "logs/measures_v2_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    timing: dict = {"owl_s": 0.0, "decode_wait_s": 0.0}
    box: dict = {}
    ready = threading.Event()

    def start():                                   # the server loads while OWLv2 starts
        try:
            box["p"] = V.start_server(gpu, port, log, ctx=max(8192, 4096 * slots), parallel=slots, seed=42)
            timing["vlm_server_s"] = round(time.monotonic() - t_all, 1)
        finally:
            ready.set()
    vlm_busy = [None, None]                        # first submission, last answer (monotonic)

    def ask(text, images, schema):
        ready.wait()
        if "p" not in box:
            return {}
        if vlm_busy[0] is None:
            vlm_busy[0] = time.monotonic()
        r = M.ask_json(port, text, images, px, schema)
        vlm_busy[1] = time.monotonic()
        return r
    try:
        threading.Thread(target=start, daemon=True).start()
        owl = Owl({**s, "owl_threshold": thr_run}, tools + parts, "cuda:0")
        ex = ThreadPoolExecutor(slots)
        futs: dict = {}                            # (variant, frame) -> future of the gaze and hands answer
        per: dict[int, list[dict]] = {}
        hand_jpg: dict[tuple[int, float], str] = {}   # (subject, t) -> the hand crop as the VLM gets it (event checks)
        buf: list[tuple] = []
        n_owl = 0

        def flush():
            if buf:
                t0 = time.monotonic()
                dets = owl.detect([b[3] for b in buf])
                timing["owl_s"] += time.monotonic() - t0
                for (k, t, b0, _, torso, wr), d in zip(buf, dets):
                    per.setdefault(k, []).append({"t": t, "torso": torso, "wrists": wr, "dets": [
                        (n, [b[0] + b0[0], b[1] + b0[1], b[2] + b0[0], b[3] + b0[1]], sc) for n, b, sc in d]})
                buf.clear()
        vset, oset, lset = set(vlm_want), set(owl_want), set(labels)
        q: queue.Queue = queue.Queue(maxsize=48)

        def reader():                              # decoding in its own thread (rule amendment 1)
            t0 = time.monotonic()
            try:
                for item in frames_of(video, sorted(vset | oset), W, H, owl_step):
                    q.put(item)
            except Exception as e:                 # handed to the main thread
                q.put(e)
            finally:
                timing["decode_s"] = round(time.monotonic() - t0, 1)
                q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        q_main, q_extra = M.gaze_hands_prompt(), M.gaze_hands_prompt_extra()
        while True:
            t0 = time.monotonic()
            item = q.get()
            timing["decode_wait_s"] += time.monotonic() - t0
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            f, frame = item
            if f in vset:
                c = subject_crop(frame, boxes.get(f))
                if c is not None:
                    crop_b64, full_b64 = M.encode(c, px), M.encode(frame, full_px)
                    w = F.at(f)
                    hh = None
                    if w is not None and (s["vlm_head_hands"] or (a.variants and f in lset)):
                        sub = F.subjects[w[0]]
                        b = M.head_hands_box(sub.cs.xy[w[1]].astype(np.float64), sub.cs.valid[w[1]],
                                             float(sub.cs.torso or 0), W, H)
                        hh = None if b is None else M.encode_up(frame[b[1]:b[3], b[0]:b[2]], px)
                    if s["vlm_head_hands"]:                # the frozen gaze and hands call (variant e)
                        futs[("main", f)] = ex.submit(ask, q_extra, [crop_b64, full_b64] + ([hh] if hh else []),
                                                      M.GAZE_HANDS_SCHEMA)
                    else:
                        futs[("main", f)] = ex.submit(ask, q_main, [crop_b64, full_b64], M.GAZE_HANDS_SCHEMA)
                    if a.variants and f in lset:
                        futs[("e", f)] = ex.submit(ask, q_extra, [crop_b64, full_b64] + ([hh] if hh else []),
                                                   M.GAZE_HANDS_SCHEMA)
                        futs[("f", f)] = ex.submit(ask, q_main, [crop_b64, M.encode(frame, int(s["full_px_small"]))],
                                                   M.GAZE_HANDS_SCHEMA)
            w = F.at(f) if f in oset else None
            if w is None:
                continue
            sub = F.subjects[w[0]]
            xy, val, torso = sub.cs.xy[w[1]].astype(np.float64), sub.cs.valid[w[1]], float(sub.cs.torso or 0)
            hb = hands_box(xy, val, torso, float(s["crop_margin_torso"]), W, H)
            if hb is None:
                continue
            crop = frame[hb[1]:hb[3], hb[0]:hb[2]]
            t = round(f / fps, 3)
            hand_jpg[(w[0], t)] = M.encode(crop, px)
            if not moving[min(f, n_frames)]:       # OWLv2 only where a wrist moves (rule amendment 1)
                continue
            n_owl += 1
            buf.append((w[0], t, hb, crop.copy(), torso,
                        {side: (xy[j].tolist() if val[j] else None) for side, j in (("left", L_WRI), ("right", R_WRI))}))
            if len(buf) >= int(s["owl_batch"]):
                flush()
        flush()
        timing["decode_and_owl_wall_s"] = round(time.monotonic() - t_all, 1)
        ready.wait()
        if "p" not in box:
            raise RuntimeError(f"llama-server did not start; see {log}")
        check_cache: dict = {}

        def near_jpg(e, dt):
            g = round(round((e["t_s"] + dt) * fps / owl_step) * owl_step / fps, 3)
            return hand_jpg.get((e["subject"], g))

        def check(e, how):
            key = (how, e["subject"], e["kind"], e["t_s"])
            if key not in check_cache:
                if how == "1s":
                    imgs = [x for x in (near_jpg(e, dt) for dt in CHECK_DT) if x is not None]
                    text = M.event_prompt(e["kind"])
                else:
                    ba = float(s["check_ba_s"])
                    imgs = [x for x in (near_jpg(e, -ba), near_jpg(e, ba)) if x is not None]
                    imgs = imgs if len(imgs) == 2 else []
                    text = M.before_after_prompt(e["kind"])
                check_cache[key] = (ask(text, imgs, M.EVENT_SCHEMA).get("answer", "cannot see") if imgs else "cannot see")
            return check_cache[key]

        def candidates(thr):
            return sorted(({**e, "subject": int(k)} for k, smp in per.items() for e in M.events_from(smp, set(tools), s, thr)),
                          key=lambda e: e["t_s"])
        plans = {"current": (thr_main, "1s" if s["verify_vlm"] else None)}
        if a.variants:
            plans.update({"a_no_check": (thr_main, None), "b_before_after": (thr_main, "ba"),
                          "c_threshold_lower": (float(s["owl_threshold_lower"]), "1s")})
        tool_var = {}
        for name, (thr, how) in plans.items():
            cands = [dict(e) for e in candidates(thr)]
            if how is not None:
                for e, ans in zip(cands, ex.map(lambda e: check(e, how), cands)):
                    e["vlm"] = ans
            evs = [e for e in cands if how is None or e.get("vlm") != "no"]
            hold = [{"subject": int(k), **h} for k, smp in per.items() for h in M.held_episodes(smp, s, thr)]
            tool_var[name] = {"threshold": thr, "check": how, "candidates": len(cands), "events": evs,
                              "candidate_events": cands, "holdings": hold}
        answers = {key: fu.result() for key, fu in futs.items()}
        ex.shutdown()
        timing["vlm_busy_s"] = round((vlm_busy[1] or t_all) - (vlm_busy[0] or t_all), 1)
    finally:
        if box.get("p") is not None:
            box["p"].terminate()
            box["p"].wait(timeout=60)
        lock.close()
        (root / RUNNING).unlink(missing_ok=True)
    main_ans = {f: r for (v, f), r in answers.items() if v == "main"}
    frames = answers_with_fallback(vlm_want, main_ans, F, fps, cfg["motion"], M.GAZE_SET[0])
    grid = {f for f in range(0, n_frames, vlm_step)}
    for r in frames:                               # the per phase shares use the regular answers only
        r["grid"] = r["frame"] in grid
    timing.update(owl_s=round(timing["owl_s"], 1), decode_wait_s=round(timing["decode_wait_s"], 1),
                  total_s=round(time.monotonic() - t_all, 1), owl_samples=n_owl, owl_samples_all=len(hand_jpg),
                  vlm_requests=len(futs) + len(check_cache))
    cur = tool_var["current"]
    rec = {"version": VERSION, "created_utc": utc_now(), "run": root.name, "settings": s,
           "tools_experimental": True,                # frozen 2026-11-30: the tool events are experimental (rule.md)
           "vocabulary": {"tools": tools, "parts": parts}, "candidates": cur["candidates"],
           "dropped_by_vlm": cur["candidates"] - len(cur["events"]), "events": cur["events"],
           "candidate_events": cur["candidate_events"], "frames": frames,
           "per_phase": shares(root, frames, cur["events"], M.GAZE_SET[0]), "timing": timing,
           "video_s": float(cfr["duration_s"]),
           # detections without boxes, for the diagnostics (time, subject, class, score)
           "detections": [[x["t"], int(k), n, round(sc, 3)] for k, smp in per.items() for x in smp for n, _, sc in x["dets"]]}
    if a.variants:
        rec["variants"] = {
            "tools": tool_var,
            "gaze_hands": {"d_current": frames,
                           **{name: answers_with_fallback(labels, {f: r for (v, f), r in answers.items() if v == key},
                                                          F, fps, cfg["motion"], M.GAZE_SET[0])
                              for key, name in (("e", "e_head_hands_crop"), ("f", "f_small_full_frame"))}}}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out)
    print(f"measures_v2: {len(cur['events'])} events ({cur['candidates']} candidates), {len(frames)} frames answered; "
          f"{timing['total_s']} s for {float(cfr['duration_s']):.0f} s of video (decode {timing.get('decode_s')} s, OWLv2 "
          f"{timing['owl_s']} s on {n_owl} of {len(hand_jpg)} samples, VLM busy {timing['vlm_busy_s']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
