"""Measurements v2 (Week 13, rule experiments/w13-measurements-v2/rule.md): #7 tool pickup, #8 object placement,
#9 two hand cooperation, #10 gaze.

- Objects: OWLv2 (open vocabulary, code/configs/tool_vocab.toml) at owl_fps on a crop around the tracked worker's hands.
- Holding: a wrist holds an object while it lies within the object's box grown by hold_dist_torso torso lengths; a holding
  starts after hold_on_s and ends after release_s without it (hysteresis) and counts from min_hold_s on.
  Pickup = a holding of a tool starts. Placement = a holding ends and the object then moves less than still_torso torso
  lengths over still_s. Optional check: the VLM looks at about 1 s around each candidate and drops a "no".
- Gaze and both hands: Qwen3 VL (llama-server) at vlm_fps with a crop of the worker and the full frame, answers constrained to
  the label sets of the Labels page; "cannot see" falls back to the v1 keypoint method when it is scored.
Writes nothing itself: tools/measures_v2.py stores the result as <run>/measures_v2.json.
"""
from __future__ import annotations

import json
import tomllib
import urllib.request
from pathlib import Path

import numpy as np

from ..storage.files import REPO_ROOT
from .vlm import jpeg

GAZE_SET = ["towards the hands or the work", "left (in the image)", "right (in the image)", "up", "away from the camera",
            "cannot see"]
HANDS_SET = ["yes", "no", "cannot see"]
EVENT_SET = ["yes", "no", "cannot see"]
HANDS_RULE = ("Both hands working = yes only if both hands do the task (holding, turning, guiding a part or tool), even if "
              "they do different things. A hand that only braces the body or rests = no.")
L_WRI, R_WRI = 9, 10


def settings() -> dict:
    return tomllib.loads((REPO_ROOT / "code/configs/measures_v2.toml").read_text())["measures_v2"]


def vocabulary() -> tuple[list[str], list[str]]:
    v = tomllib.loads((REPO_ROOT / "code/configs/tool_vocab.toml").read_text())
    return list(v["tools"]), list(v["parts"])


# --- holding and events (pure functions, tested without a GPU) ----------------------------------------------------------

def near(box, p, pad: float) -> bool:
    return box[0] - pad <= p[0] <= box[2] + pad and box[1] - pad <= p[1] <= box[3] + pad


def holdings(times: np.ndarray, held: list[str | None], s: dict) -> list[dict]:
    """[{"label", "start_s", "end_s"}] from the label a wrist holds at each sample (None = nothing), with hysteresis."""
    out, cur, since, last_seen = [], None, None, None
    for t, lab in zip(times, held):
        if cur is None:
            if lab is not None:
                if since is None or since[0] != lab:
                    since = (lab, t)
                if t - since[1] >= s["hold_on_s"]:
                    cur, last_seen = {"label": lab, "start_s": float(since[1])}, t
            else:
                since = None
        else:
            if lab == cur["label"]:
                last_seen = t
            elif t - last_seen >= s["release_s"]:
                cur["end_s"] = float(last_seen)
                out.append(cur)
                cur, since = None, ((lab, t) if lab is not None else None)
    if cur is not None:
        cur["end_s"] = float(last_seen)
        out.append(cur)
    return [h for h in out if h["end_s"] - h["start_s"] >= s["min_hold_s"]]


def stays_still(track: list[tuple[float, np.ndarray]], t_end: float, torso: float, s: dict) -> bool:
    """The object's box centres after the release (time, centre) move less than still_torso torso lengths over still_s."""
    after = [c for t, c in track if t_end < t <= t_end + s["still_s"]]
    if len(after) < 2:
        return False
    a = np.asarray(after, float)
    return float(np.max(np.linalg.norm(a - a[0], axis=1))) < s["still_torso"] * torso


def held_episodes(samples: list[dict], s: dict, thr: float = 0.0) -> list[dict]:
    """[{"hand", "label", "start_s", "end_s"}]: the holdings of both wrists, from detections scoring at least thr."""
    out = []
    times = np.array([x["t"] for x in samples], float)
    for hand in ("left", "right"):
        held = []
        for x in samples:
            w, pad = x["wrists"].get(hand), s["hold_dist_torso"] * x["torso"]
            cand = [(sc, lab) for lab, box, sc in x["dets"] if sc >= thr and w is not None and near(box, w, pad)]
            held.append(max(cand)[1] if cand else None)
        out += [{"hand": hand, **h} for h in holdings(times, held, s)]
    return out


def events_from(samples: list[dict], tools: set[str], s: dict, thr: float = 0.0) -> list[dict]:
    """Candidate events of one subject. samples: [{"t", "torso", "wrists": {"left": xy or None, ...},
    "dets": [(label, box xyxy, score)]}] in time order (frame pixels); only detections scoring at least thr count."""
    out = []
    torso = float(np.median([x["torso"] for x in samples])) if samples else 0.0
    for h in held_episodes(samples, s, thr):
        hand = h["hand"]
        if h["label"] in tools:
            out.append({"kind": "pickup", "hand": hand, "t_s": round(h["start_s"], 2), "object": h["label"],
                        "held_s": round(h["end_s"] - h["start_s"], 2)})
        ref = next((y["wrists"].get(hand) for y in samples if abs(y["t"] - h["end_s"]) < 1e-6), None)
        track = []
        for x in samples:                                 # the box of this label nearest to the wrist at the release
            boxes = [b for lab, b, sc in x["dets"] if lab == h["label"] and sc >= thr]
            if boxes and ref is not None:
                c = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in boxes]
                track.append((x["t"], np.asarray(min(c, key=lambda q: np.hypot(q[0] - ref[0], q[1] - ref[1])))))
        if stays_still(track, h["end_s"], torso, s):
            out.append({"kind": "placement", "hand": hand, "t_s": round(h["end_s"], 2), "object": h["label"],
                        "held_s": round(h["end_s"] - h["start_s"], 2)})
    return sorted(out, key=lambda e: e["t_s"])


# --- the VLM -------------------------------------------------------------------------------------------------------------

def encode(img: np.ndarray, px: int) -> str:
    """The base64 JPEG the VLM gets (long side px), made once when the frame is decoded."""
    return jpeg(img, px)


def ask_json(port: int, text: str, images: list[np.ndarray], px: int, schema: dict, seed: int = 42) -> dict:
    """One constrained answer of the VLM (llama-server JSON schema); {} if it cannot be read."""
    # an image is an RGB array or an already encoded JPEG (base64 text, see encode)
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + (f if isinstance(f, str) else jpeg(f, px))}}
               for f in images]
    content.append({"type": "text", "text": text})
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 80, "seed": seed,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])
    except Exception:
        return {}


GAZE_HANDS_SCHEMA = {"type": "object", "properties": {"gaze": {"type": "string", "enum": GAZE_SET},
                                                     "both_hands": {"type": "string", "enum": HANDS_SET}},
                     "required": ["gaze", "both_hands"]}
EVENT_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": EVENT_SET}}, "required": ["answer"]}


def gaze_hands_prompt() -> str:
    return ("The first image shows one worker in a train bogie maintenance workshop (a crop); the second image is the full "
            "frame for context. Answer for that worker only.\n"
            "1. gaze: where does the worker look, as seen in the image? One of: " + ", ".join(GAZE_SET) + ".\n"
            "2. both_hands: are both hands doing the task? One of: " + ", ".join(HANDS_SET) + ". " + HANDS_RULE + "\n"
            "Answer with JSON only.")


def gaze_hands_prompt_extra() -> str:
    """Variant (e): the same question with a third image, an upscaled view of the head and both hands."""
    return gaze_hands_prompt().replace("the second image is the full frame for context.",
                                       "the second image is the full frame for context; the third image is a closer view "
                                       "of the same worker's head and hands.")


def before_after_prompt(kind: str) -> str:
    """Variant (b): two hand crops, about 0.5 s before and after the candidate."""
    q = ("Is the hand empty in the first image and holding an object in the second?" if kind == "pickup" else
         "Is an object in the hand in the first image and released in the second?")
    return ("The two images show one worker's hands in a train bogie maintenance workshop, about one second apart, in time "
            f"order. {q} Answer yes, no or cannot see, as JSON.")


def encode_up(img: np.ndarray, px: int) -> str:
    """As encode, but small crops are also enlarged to px on the long side (variant (e))."""
    import cv2
    h, w = img.shape[:2]
    k = px / max(h, w)
    if k > 1:
        img = cv2.resize(img, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_CUBIC)
    return jpeg(img, px)


def head_hands_box(xy: np.ndarray, valid: np.ndarray, torso: float, w: int, h: int, margin: float = 0.3):
    """The box around the visible face keypoints (0 to 4) and wrists (9, 10), grown by margin torso lengths; or None."""
    pts = [xy[j] for j in (0, 1, 2, 3, 4, L_WRI, R_WRI) if valid[j] and np.isfinite(xy[j]).all()]
    if len(pts) < 2 or not torso:
        return None
    p = np.asarray(pts, float)
    (x0, y0), (x1, y1) = p.min(0) - margin * torso, p.max(0) + margin * torso
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    return (x0, y0, x1, y1) if x1 - x0 >= 16 and y1 - y0 >= 16 else None


def event_prompt(kind: str) -> str:
    act = "pick up a tool or an object" if kind == "pickup" else "put down an object and let go of it"
    return (f"These frames come from about one second of video, in time order, around one worker's hands in a train bogie "
            f"maintenance workshop. Does a hand of the worker {act} in these frames? Answer yes, no or cannot see, as JSON.")


# --- reading the stored result (Results page, PDF report) ----------------------------------------------------------------

def load(root: Path) -> dict | None:
    """<run>/measures_v2.json, or None."""
    p = Path(root) / "measures_v2.json"
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except (OSError, ValueError):
        return None


def running(root: Path) -> bool:
    return (Path(root) / "measures_v2.running").is_file()


def per_phase(rec: dict, steps: list[dict]) -> list[dict]:
    """Per phase of steps ([{"label", "start_s", "end_s"}]): the share of answers with the gaze towards the hands or the
    work, the share with both hands working, and the pickups and placements in it."""
    out = []
    for st in steps:
        if st["label"] == "other":
            continue
        a, b = float(st["start_s"]), float(st["end_s"])
        rows = [r for r in rec["frames"] if a <= r["t_s"] < b and r.get("grid", True)]   # not the extra labelled frames
        g = [r["gaze"] for r in rows if r["gaze"] not in (None, "cannot see", "facing the camera")]
        h = [r["both_hands"] for r in rows if r["both_hands"] in ("yes", "no")]
        ev = [e for e in rec["events"] if a <= e["t_s"] < b]
        out.append({"phase": st["label"], "start_s": a, "end_s": b,
                    "gaze_work_share": round(sum(x == GAZE_SET[0] for x in g) / len(g), 3) if g else None, "gaze_answers": len(g),
                    "both_hands_share": round(sum(x == "yes" for x in h) / len(h), 3) if h else None, "hands_answers": len(h),
                    "pickups": sum(e["kind"] == "pickup" for e in ev), "placements": sum(e["kind"] == "placement" for e in ev)})
    return out


def report_lines(rec: dict, steps: list[dict]) -> list[str]:
    """The text of the PDF page "Measurements v2"."""
    pct = lambda x: "-" if x is None else f"{100 * x:.0f} %"
    L = ["Measurements v2 (#7 tool pickup, #8 object placement, #9 two hand cooperation, #10 gaze), made "
         f"{rec['created_utc']}. Validated on held out labels only after the tag measurements-v2-freeze; see the validation report.",
         f"Tool events (EXPERIMENTAL, not validated: the detector often names the same tool in every frame): "
         f"{len(rec['events'])} ({rec['candidates']} candidates from the open vocabulary detector, "
         f"{rec['dropped_by_vlm']} dropped by the VLM check).", "",
         f"{'phase':<30} {'gaze to work':>12} {'both hands':>11} {'pickups':>8} {'placements':>11}"]
    for p in per_phase(rec, steps):
        L.append(f"{p['phase'][:30]:<30} {pct(p['gaze_work_share']):>12} {pct(p['both_hands_share']):>11} {p['pickups']:>8} {p['placements']:>11}")
    L += ["", f"{'time':>9}  {'event':<10} {'hand':<6} object"]
    for e in rec["events"]:
        L.append(f"{e['t_s']:>8.1f}s  {e['kind']:<10} {e['hand']:<6} {e['object']}")
    if not rec["events"]:
        L.append("no tool event found")
    return L
