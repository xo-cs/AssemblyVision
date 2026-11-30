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
        except (OSError, KeyError, ValueError):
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
        rows = [r for r in frames if st.start_s <= r["t_s"] < st.end_s]
        g = [r["gaze"] for r in rows if r["gaze"] not in (None, "cannot see")]
        h = [r["both_hands"] for r in rows if r["both_hands"] in ("yes", "no")]
        inside = [e for e in events if st.start_s <= e["t_s"] < st.end_s]
        out.append({"phase": st.label, "start_s": round(st.start_s, 2), "end_s": round(st.end_s, 2),
                    "gaze_work_share": round(sum(x == gaze_work for x in g) / len(g), 3) if g else None, "gaze_answers": len(g),
                    "both_hands_share": round(sum(x == "yes" for x in h) / len(h), 3) if h else None, "hands_answers": len(h),
                    "pickups": sum(e["kind"] == "pickup" for e in inside), "placements": sum(e["kind"] == "placement" for e in inside)})
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m assemblyvision.tools.measures_v2")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gpu", type=int)
    p.add_argument("--port", type=int)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    from ..analysis import measures_v2 as M
    s = M.settings()
    gpu = s["gpu"] if a.gpu is None else a.gpu
    os.environ.update(XDG_CONFIG_HOME=str(REPO_ROOT / ".config"), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      CUDA_VISIBLE_DEVICES=str(gpu),           # before torch starts: OWLv2 sees only this GPU
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")          # the local weights only, no network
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
    px, slots = int(s["vlm_px"]), int(s["vlm_slots"])
    owl_step = max(1, int(round(fps / float(s["owl_fps"]))))
    vlm_step = max(1, int(round(fps / float(s["vlm_fps"]))))
    n_frames = int(round(float(cfr["duration_s"]) * fps))
    vlm_want = sorted({f for f in range(0, n_frames, vlm_step) if f in boxes} | {f for f in label_frames(root) if f in boxes})
    owl_want = [f for f in range(0, n_frames, owl_step) if F.at(f) is not None]
    (root / RUNNING).write_text(utc_now())
    lock = take_lock(gpu)
    log = root / "measures_v2_server.log" if source == "qisens" else REPO_ROOT / "logs/measures_v2_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.monotonic()
    timing: dict = {}
    box: dict = {}
    ready = threading.Event()

    def start():                                   # the server loads while OWLv2 starts
        try:
            box["p"] = V.start_server(gpu, port, log, ctx=max(8192, 4096 * slots), parallel=slots, seed=42)
            timing["vlm_server_s"] = round(time.monotonic() - t_all, 1)
        finally:
            ready.set()
    try:
        threading.Thread(target=start, daemon=True).start()
        owl = Owl(s, tools + parts, "cuda:0")
        q_text = M.gaze_hands_prompt()
        ex = ThreadPoolExecutor(slots)
        futs = {}

        def ask(f, crop_b64, full_b64):
            ready.wait()
            return M.ask_json(port, q_text, [crop_b64, full_b64], px, M.GAZE_HANDS_SCHEMA) if "p" in box else {}
        per: dict[int, list[dict]] = {}
        hand_jpg: dict[tuple[int, float], str] = {}     # (subject, t) -> the hand crop as the VLM gets it (event check)
        buf: list[tuple] = []

        def flush():
            if buf:
                for (k, t, b0, _, torso, wr), d in zip(buf, owl.detect([b[3] for b in buf])):
                    per.setdefault(k, []).append({"t": t, "torso": torso, "wrists": wr, "dets": [
                        (n, [b[0] + b0[0], b[1] + b0[1], b[2] + b0[0], b[3] + b0[1]], sc) for n, b, sc in d]})
                buf.clear()
        t0 = time.monotonic()
        vset, oset = set(vlm_want), set(owl_want)
        for f, frame in frames_of(video, sorted(vset | oset), W, H, owl_step):
            if f in vset:
                c = subject_crop(frame, boxes.get(f))
                if c is not None:
                    futs[f] = ex.submit(ask, f, M.encode(c, px), M.encode(frame, px))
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
            buf.append((w[0], t, hb, crop, torso,
                        {side: (xy[j].tolist() if val[j] else None) for side, j in (("left", L_WRI), ("right", R_WRI))}))
            if len(buf) >= int(s["owl_batch"]):
                flush()
        flush()
        timing["decode_and_owl_s"] = round(time.monotonic() - t0, 1)
        cands = sorted(({**e, "subject": int(k)} for k, smp in per.items() for e in M.events_from(smp, set(tools), s)),
                       key=lambda e: e["t_s"])
        ready.wait()
        if "p" not in box:
            raise RuntimeError(f"llama-server did not start; see {log}")
        t0 = time.monotonic()

        def check(e):
            near = [hand_jpg.get((e["subject"], round(round((e["t_s"] + dt) * fps / owl_step) * owl_step / fps, 3))) for dt in CHECK_DT]
            imgs = [x for x in near if x is not None]
            if not imgs:
                return "cannot see"
            return M.ask_json(port, M.event_prompt(e["kind"]), imgs, px, M.EVENT_SCHEMA).get("answer", "cannot see")
        if s["verify_vlm"] and cands:
            for e, ans in zip(cands, ex.map(check, cands)):
                e["vlm"] = ans
        events = [e for e in cands if not s["verify_vlm"] or e.get("vlm") != "no"]
        answers = {f: fu.result() for f, fu in futs.items()}
        ex.shutdown()
        timing["vlm_after_decode_s"] = round(time.monotonic() - t0, 1)
    finally:
        if box.get("p") is not None:
            box["p"].terminate()
            box["p"].wait(timeout=60)
        lock.close()
        (root / RUNNING).unlink(missing_ok=True)
    frames = answers_with_fallback(vlm_want, answers, F, fps, cfg["motion"], M.GAZE_SET[0])
    timing["total_s"] = round(time.monotonic() - t_all, 1)
    rec = {"version": VERSION, "created_utc": utc_now(), "run": root.name, "settings": s,
           "vocabulary": {"tools": tools, "parts": parts}, "candidates": len(cands), "dropped_by_vlm": len(cands) - len(events),
           "events": events, "candidate_events": cands, "frames": frames,
           "per_phase": shares(root, frames, events, M.GAZE_SET[0]), "timing": timing,
           "video_s": float(cfr["duration_s"])}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out)
    print(f"measures_v2: {len(events)} events ({len(cands)} candidates), {len(frames)} frames answered; {timing['total_s']} s "
          f"for {float(cfr['duration_s']):.0f} s of video")
    return 0


if __name__ == "__main__":
    sys.exit(main())
