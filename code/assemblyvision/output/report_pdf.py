"""The PDF of a run report, laid out as an analysis report (2026-12-04). Matplotlib only (no extra package).

A4 portrait. Every page: the QiSens logo left and "AssemblyVision · Motion Analysis Report" right above a thin line; a footer
with page X of Y, the run ID, the date it was made and "Confidential, QiSens". Page 1 is the executive summary; then the
numbered sections 1 to 6 and the full metrics table as Appendix A. Tables never run over a page: long ones are cut with a
"continued" header, the metrics only in the appendix. Fonts: Noto Sans with Noto Sans CJK JP as the fallback for Japanese.
The figures are made from the run's stored files (steps, metrics, keypoints, the overlay video for still frames); the
video is only read. Called by output/report.py (write_pdf).
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

W_IN, H_IN = 8.27, 11.69                 # A4
M_L, M_R, M_T, M_B = 0.75, 0.75, 1.05, 0.85    # margins (inch); the top one leaves room for the header
INK, GREY, LINE, HEAD_BG = "#111111", "#6b6b6b", "#d9d9d9", "#efefef"
LOGO = Path(__file__).resolve().parents[1] / "ui" / "static" / "qisens_logo.png"
TITLE = "AssemblyVision · Motion Analysis Report"


def fonts() -> dict:
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ("Noto Sans", "Noto Sans CJK JP", "DejaVu Sans") if f in have] or ["DejaVu Sans"]
    return {"font.family": fam, "pdf.fonttype": 42, "font.size": 9.5}


def text_width(s: str, size: float) -> float:
    """Approximate width in points (East Asian wide characters count double)."""
    w = 0.0
    for ch in s:
        w += 1.0 if unicodedata.east_asian_width(ch) in ("W", "F") else (0.6 if ch.isupper() or ch.isdigit() else 0.48)
    return w * size


def wrap(text: str, size: float, width_pt: float) -> list[str]:
    out = []
    for para in str(text).split("\n"):
        line = ""
        for word in para.split(" "):
            cand = f"{line} {word}".strip()
            if text_width(cand, size) <= width_pt or not line:
                line = cand
            else:
                out.append(line)
                line = word
        out.append(line)
    return out


def clip(s: str, size: float, width_pt: float) -> str:
    s = str(s)
    if text_width(s, size) <= width_pt:
        return s
    while s and text_width(s + "…", size) > width_pt:
        s = s[:-1]
    return s + "…"


class Doc:
    """Pages as lists of drawing steps (a figure in inch coordinates, y from the top); drawn once the page count is known."""

    def __init__(self):
        self.pages: list[list] = []
        self.y = 0.0
        self.new_page()

    @property
    def width(self) -> float:
        return W_IN - M_L - M_R

    def new_page(self) -> None:
        self.pages.append([])
        self.y = M_T

    def room(self, h: float) -> None:
        if self.y + h > H_IN - M_B:
            self.new_page()

    def draw(self, fn) -> None:
        self.pages[-1].append(fn)

    def text(self, s: str, size: float = 9.5, weight: str = "normal", color: str = INK, gap: float = 0.06,
             indent: float = 0.0) -> None:
        lines = wrap(s, size, (self.width - indent) * 72)
        lh = size * 1.42 / 72
        for ln in lines:
            self.room(lh)
            y = self.y
            self.draw(lambda fig, ax, y=y, ln=ln: ax.text(M_L + indent, y, ln, fontsize=size, weight=weight, color=color, va="top"))
            self.y += lh
        self.y += gap

    def heading(self, s: str, size: float = 14.0) -> None:
        self.room(2.2)                                   # a section heading keeps some of its content with it
        self.y += 0.12
        y = self.y
        self.draw(lambda fig, ax, y=y: ax.text(M_L, y, s, fontsize=size, weight="bold", color=INK, va="top"))
        self.y += size * 1.5 / 72 + 0.08

    def subheading(self, s: str) -> None:
        self.room(0.5)
        self.y += 0.04
        y = self.y
        self.draw(lambda fig, ax, y=y: ax.text(M_L, y, s, fontsize=11, weight="bold", color=INK, va="top"))
        self.y += 11 * 1.45 / 72 + 0.04

    def image(self, rgb: np.ndarray | None, max_h: float, width: float | None = None, x: float | None = None) -> None:
        if rgb is None:
            return
        h_px, w_px = rgb.shape[:2]
        w = min(width or self.width, self.width)
        h = w * h_px / w_px
        if h > max_h:
            h, w = max_h, max_h * w_px / h_px
        self.room(h + 0.05)
        y, x0 = self.y, (M_L + (self.width - w) / 2) if x is None else x
        def draw(fig, ax, y=y, x0=x0, w=w, h=h):
            a = fig.add_axes([x0 / W_IN, 1 - (y + h) / H_IN, w / W_IN, h / H_IN])
            a.imshow(rgb)
            _bare(a)
        self.draw(draw)
        self.y += h + 0.1

    def table(self, head: list[str], rows: list[list], widths: list[float], size: float = 8.5, num: set[int] = frozenset(),
              title_more: str = "") -> None:
        """Rows that do not fit on the page go on to the next one under the header row again."""
        rh = size * 1.95 / 72
        xs = [M_L]
        for w in widths:
            xs.append(xs[-1] + w * self.width / sum(widths))
        i = 0
        while i < len(rows) or i == 0:
            self.room(rh * 3 + (0.2 if i else 0))
            if i:                                        # the rest of a table on a new page: say so above it
                yc = self.y
                self.draw(lambda fig, ax, yc=yc: ax.text(M_L, yc, "Table continued", fontsize=7.5, color=GREY, va="top"))
                self.y += 0.2
            y0 = self.y
            fit = max(1, int((H_IN - M_B - y0 - rh) // rh))
            chunk = rows[i:i + fit]

            def draw(fig, ax, y0=y0, chunk=chunk):
                ax.add_patch(_rect(M_L, y0, self.width, rh, HEAD_BG))
                for k, h in enumerate(head):
                    tx = xs[k + 1] - 0.06 if k in num else xs[k] + 0.06
                    ax.text(tx, y0 + rh / 2, h, fontsize=size, weight="bold",
                            color=INK, va="center", ha="right" if k in num else "left")
                for r, row in enumerate(chunk):
                    yy = y0 + rh * (r + 1)
                    ax.plot([M_L, M_L + self.width], [yy + rh, yy + rh], color=LINE, lw=0.5)
                    for k, c in enumerate(row):
                        cw = (xs[k + 1] - xs[k]) * 72 - 8
                        tx = xs[k + 1] - 0.06 if k in num else xs[k] + 0.06
                        ax.text(tx, yy + rh / 2, clip("" if c is None else c, size, cw), fontsize=size, color=INK,
                                va="center", ha="right" if k in num else "left")
            self.draw(draw)
            self.y = y0 + rh * (len(chunk) + 1) + 0.12
            i += len(chunk)
            if not rows:
                break

    def stat_boxes(self, items: list[tuple[str, str, str]]) -> None:
        """Up to 4 boxes per row: (label, value, note)."""
        per, gap, bh = 4, 0.12, 0.92
        bw = (self.width - gap * (per - 1)) / per
        for r in range(0, len(items), per):
            self.room(bh + 0.1)
            y = self.y
            for k, (lab, val, note) in enumerate(items[r:r + per]):
                x = M_L + k * (bw + gap)

                def draw(fig, ax, x=x, y=y, lab=lab, val=val, note=note):
                    ax.add_patch(_rect(x, y, bw, bh, "#ffffff", edge="#c8c8c8"))
                    ax.text(x + 0.12, y + 0.14, lab, fontsize=8, color=GREY, va="top")
                    ax.text(x + 0.12, y + 0.36, clip(val, 17, (bw - 0.24) * 72), fontsize=17, weight="bold", color=INK, va="top")
                    if note:
                        ax.text(x + 0.12, y + 0.72, clip(note, 7, (bw - 0.24) * 72), fontsize=7, color=GREY, va="top")
                self.draw(draw)
            self.y = y + bh + 0.14

    def render(self, path: Path, meta: dict, footer: str) -> int:
        from matplotlib import pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        logo = _logo()
        n = len(self.pages)
        with PdfPages(path, metadata=meta) as pdf:
            for i, steps in enumerate(self.pages):
                fig = plt.figure(figsize=(W_IN, H_IN))
                ax = fig.add_axes([0, 0, 1, 1])
                ax.set_xlim(0, W_IN)
                ax.set_ylim(H_IN, 0)
                ax.axis("off")
                if logo is not None:                    # header: logo left, title right, a thin line under both
                    lh = 0.42
                    lw = lh * logo.shape[1] / logo.shape[0]
                    fig.add_axes([M_L / W_IN, 1 - (0.36 + lh) / H_IN, lw / W_IN, lh / H_IN]).imshow(logo)
                    _bare(fig.axes[-1])
                ax.text(W_IN - M_R, 0.62, TITLE, fontsize=9.5, color=INK, ha="right", va="center")
                ax.plot([M_L, W_IN - M_R], [0.86, 0.86], color=INK, lw=0.6)
                ax.plot([M_L, W_IN - M_R], [H_IN - 0.62, H_IN - 0.62], color=LINE, lw=0.5)
                ax.text(M_L, H_IN - 0.45, footer, fontsize=7.5, color=GREY, va="center")
                ax.text(W_IN - M_R, H_IN - 0.45, f"Page {i + 1} of {n}", fontsize=7.5, color=GREY, ha="right", va="center")
                for fn in steps:
                    fn(fig, ax)
                pdf.savefig(fig)
                plt.close(fig)
        return n


def _bare(ax) -> None:
    ax.set_axis_off()


def _rect(x, y, w, h, face, edge=None):
    from matplotlib.patches import FancyBboxPatch, Rectangle
    if edge:
        return FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", facecolor=face, edgecolor=edge, lw=0.6)
    return Rectangle((x, y), w, h, facecolor=face, edgecolor="none")


def _logo() -> np.ndarray | None:
    """The logo without its transparent margins, on white (RGB)."""
    import cv2
    if not LOGO.is_file():
        return None
    im = cv2.imread(str(LOGO), cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3 and im.shape[2] == 4:
        a = im[:, :, 3] > 8
        ys, xs = np.nonzero(a)
        if len(xs):
            im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        alpha = im[:, :, 3:4].astype(np.float32) / 255
        im = (im[:, :, :3].astype(np.float32) * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


# --- content ---------------------------------------------------------------------------------------------------------

def _clock(s) -> str:
    s = max(0, int(round(float(s))))
    return f"{s // 60}:{s % 60:02d}"


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def phase_totals(steps: list[dict]) -> list[tuple[str, float]]:
    tot: dict[str, float] = {}
    for s in steps:
        if s["label"] != "other":
            tot[s["label"]] = tot.get(s["label"], 0.0) + float(s["end_s"]) - float(s["start_s"])
    return list(tot.items())


def still_frame(root: Path, t_s: float, fps: float, offset: float, max_w: int = 900) -> np.ndarray | None:
    """The overlay video's frame at run time t_s (RGB), else the raw video's; None if neither can be read."""
    import cv2
    from ..storage.files import RunPaths
    p = RunPaths(root.name, root)
    for video, t in ((p.tracks_overlay, t_s - offset), (p.cfr, t_s)):
        if not video.is_file() or t < 0:
            continue
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, img = cap.read()
        cap.release()
        if ok:
            k = min(1.0, max_w / img.shape[1])
            img = cv2.resize(img, (int(img.shape[1] * k), int(img.shape[0] * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None


def _figures(root: Path, rep: dict) -> dict:
    """Timeline, cycle times, back bending and hand reach (RGB); a figure that cannot be made is None."""
    from ..ui import charts as C
    from . import extras as X
    out = {"timeline": None, "cycles": None, "bending": None, "reach": None, "reach_cov": None}
    steps = rep["steps"]
    dur = float(rep.get("duration_s") or (max((s["end_s"] for s in steps), default=0)))
    try:
        out["timeline"] = C.timeline(steps, dur) if steps else None
    except Exception:
        pass
    try:
        out["cycles"] = X.cycle_png(rep["extra"].get("cycles") or [])
    except Exception:
        pass
    m = json.loads((root / "manifest.json").read_text())
    bands = m.get("metrics", {}).get("params", {}).get("motion", {}).get("angle_bands") or [20.0, 45.0, 60.0]
    rows, seen = [], {}
    for r in rep["metrics"]:
        if str(r.get("metric", "")).startswith("bend_b") and r.get("label") != "other":
            key = (r.get("step"), r.get("label"))
            seen.setdefault(key, [None] * 4)[int(r["metric"][6])] = _num(r.get("value"))
    rows = [(f"{k[0]} {k[1]}", v) for k, v in seen.items()]
    try:
        out["bending"] = C.bending_bars(rows, bands) if rows else None
    except Exception:
        pass
    try:
        from ..analysis.motion import MotionAnalyzer
        from ..analysis.reach import run_reach
        from ..config import Config
        from ..tools.run_pose import stored_config
        cfg = Config.load(overrides=stored_config(m))
        subjects = MotionAnalyzer(cfg).load_subjects(m, root)
        r = run_reach(subjects, steps, float(m["ingest"]["cfr"]["fps"]), None)
        out["reach"], out["reach_cov"] = C.reach_heatmap(r, ""), r.coverage
    except Exception:
        pass
    return out


def write(path: Path, rep: dict, root: Path) -> int:
    """The PDF of rep (output/report.build) for the run folder root; returns the page count."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    with plt.rc_context(fonts()):
        return _write(Path(path), rep, Path(root))


def _write(path: Path, rep: dict, root: Path) -> int:
    from . import extras as X
    from .report import video_title
    m = json.loads((root / "manifest.json").read_text())
    fps = float(m.get("ingest", {}).get("cfr", {}).get("fps") or 30.0)
    first = min((i["start_frame"] for i in m.get("shots", {}).get("items", [])), default=0)
    offset = first / fps
    figs = _figures(root, rep)
    from matplotlib import pyplot as plt
    plt.rcParams.update(fonts())                         # the chart helpers set their own font; the report text uses Noto
    extra = rep.get("extra") or {}
    sugg = extra.get("suggestions") or []
    ev = (rep.get("eval") or {}).get("metrics") or {}
    rev = rep["revision"]
    d = Doc()

    # --- page 1: executive summary ----------------------------------------------------------------------------------
    d.y = M_T + 0.05
    d.text("Executive summary", 20, "bold", gap=0.04)
    created = (rep["timestamps"].get("run_created_utc") or "")[:10]
    d.text(f"{video_title(rep)}", 12, "bold", gap=0.02)
    engine = rep.get("effective_engine") or rep.get("step_engine") or "-"
    model = m.get("variant") or m.get("config", {}).get("pose", {}).get("variant") or "-"
    d.text(f"Length {_clock(rep.get('duration_s') or 0)} min:s  ·  analysed {created}  ·  pose model YOLO26 {model}  "
           f"·  step engine {engine}  ·  revision {rev['number']} ({rev.get('note', '')})", 9, color=GREY, gap=0.14)
    boxes = [("Phases found", f"{rep['phases_found']} of {rep['phases_expected']}", "")]
    if ev.get("frame_accuracy") is not None:
        boxes.append(("Frame accuracy", f"{float(ev['frame_accuracy']):.1f} %", "against the hand labels"))
    if ev.get("boundary_mae_s") is not None:
        boxes.append(("Mean boundary error", f"{float(ev['boundary_mae_s']):.1f} s", "against the hand labels"))
    boxes.append(("Video length", _clock(rep.get("duration_s") or 0), "min:s"))
    for lab, sec in phase_totals(rep["steps"]):
        boxes.append((lab, _clock(sec), "total time, min:s"))
    d.stat_boxes(boxes[:12])
    d.subheading("Process timeline")
    d.image(figs["timeline"], 2.3)
    d.subheading("Top improvement suggestions")
    if sugg:
        for k, s in enumerate(sugg[:3]):
            d.text(f"{k + 1}. {s['phase']}: {s['suggestion']}", 9.5, "bold", gap=0.0)
            d.text(X.plain_evidence(s), 9, color=GREY, indent=0.2, gap=0.08)
    else:
        d.text("No rule was triggered for this run.", 9.5, color=GREY)
    d.text("Suggestions are rule based on the measured metrics, experimental and not validated; a person must check the "
           "video before acting.", 8, color=GREY)

    # --- 1 process timeline and cycle times ---------------------------------------------------------------------------
    d.new_page()
    d.heading("1  Process timeline and cycle times")
    d.image(figs["timeline"], 2.6)
    rows = [[s["step"] or "", s["label"], _clock(s["start_s"]), _clock(s["end_s"]), f"{float(s['end_s']) - float(s['start_s']):.1f}",
             "-" if s.get("phase_confidence") is None else f"{float(s['phase_confidence']):.2f}"] for s in rep["steps"]]
    d.table(["Step", "Phase", "Start", "End", "Duration s", "Confidence"], rows, [0.7, 3.2, 1, 1, 1.2, 1.2], num={2, 3, 4, 5})
    if figs["cycles"] is not None:
        d.subheading("Cycle times")
        d.image(figs["cycles"], 3.2)

    # --- 2 ergonomics -------------------------------------------------------------------------------------------------
    d.heading("2  Ergonomics")
    d.subheading("2.1  Back bending")
    d.text("Seconds per trunk angle band and step (B0 under 20°, B1 20 to 45°, B2 45 to 60°, B3 over 60°). The "
           "angle depends on the camera view.", 8.5, color=GREY)
    if figs["bending"] is not None:
        d.image(figs["bending"], 3.3)
    else:
        d.text("No back bending values for this run.", 9, color=GREY)
    d.subheading("2.2  Hand reach")
    if figs["reach"] is not None:
        d.text(f"Where the hands spend time over all phases; coverage {100 * float(figs['reach_cov'] or 0):.0f} % of the frames.",
               8.5, color=GREY)
        d.image(figs["reach"], 3.2, width=4.6)
    else:
        d.text("No hand reach map (the keypoints could not be read).", 9, color=GREY)
    d.subheading("2.3  Gaze and two hands per phase")
    v2 = rep.get("measures_v2")
    if v2:
        from ..analysis.measures_v2 import per_phase
        pct = lambda x: "-" if x is None else f"{100 * x:.0f} %"
        d.text("Share of the answers (one every 2 s, Qwen3 VL): gaze towards the hands or the work, and both hands doing the "
               "task. Held out agreement with a person: gaze 0.889 (meets 0.70), both hands 0.63 (misses 0.75).", 8.5, color=GREY)
        d.table(["Phase", "Gaze to work", "Answers", "Both hands", "Answers"],
                [[p["phase"], pct(p["gaze_work_share"]), p["gaze_answers"], pct(p["both_hands_share"]), p["hands_answers"]]
                 for p in per_phase(v2, rep["steps"])], [3.4, 1.3, 1, 1.3, 1], num={1, 2, 3, 4})
    else:
        d.text("This run has no gaze and two hands answers (measurements v2).", 9, color=GREY)

    # --- 3 movement ---------------------------------------------------------------------------------------------------
    d.heading("3  Movement")
    d.text("Walking path of the mid hip on the floor (3D body, GVHMR) per phase and cycle, in metres. Not validated: no walk "
           "of known distance has been measured.", 8.5, color=GREY)
    fp = extra.get("floor_path") or []
    if fp and any(f.get("path_m") is not None for f in fp):
        d.table(["Phase", "Cycle", "Path", "Phase covered"],
                [[c["phase"], c["cycle"], "-" if f["path_m"] is None else f"{f['path_m']:.2f} m", f"{100 * f['coverage']:.0f} %"]
                 for c, f in zip(extra.get("cycles") or [], fp)], [3.6, 1, 1.4, 1.6], num={1, 2, 3})
    else:
        d.text("This run has no 3D body output.", 9, color=GREY)

    # --- 4 improvement suggestions ------------------------------------------------------------------------------------
    d.heading("4  Improvement suggestions")
    d.text("Suggestions, not findings: rules on the measured metrics with team thresholds, experimental and not validated. "
           "The still frame is the overlay video at the start of the first time range.", 8.5, color=GREY)
    for k, s in enumerate(sugg):
        d.room(3.4)
        d.subheading(f"4.{k + 1}  {s['phase']}, cycle {s['cycle']}: {s['rule']}")
        d.text(s["suggestion"], 9.5, "bold", gap=0.02)
        d.text(X.plain_evidence(s), 9, gap=0.02)
        ranges = ", ".join(f"{_clock(a)} to {_clock(b)}" for a, b in s["time_ranges"])
        d.text(f"Time ranges {ranges}  ·  {s['metric']} = {s['value']} {s['unit']} (rule {s['threshold']})", 7.5, color=GREY)
        if s["time_ranges"]:
            d.image(still_frame(root, s["time_ranges"][0][0], fps, offset), 2.2, width=3.9, x=M_L)
    if not sugg:
        d.text("No rule was triggered for this run.", 9, color=GREY)

    # --- 5 tool use ---------------------------------------------------------------------------------------------------
    d.heading("5  Tool use (experimental)")
    if v2:
        evs = v2.get("events") or []
        kinds = {k: sum(e["kind"] == k for e in evs) for k in ("pickup", "placement")}
        objs: dict[str, int] = {}
        for e in evs:
            objs[e["object"]] = objs.get(e["object"], 0) + 1
        top = ", ".join(f"{o} {n}" for o, n in sorted(objs.items(), key=lambda x: -x[1])[:5]) or "none"
        d.text(f"{len(evs)} hand events: {kinds['pickup']} pickups and {kinds['placement']} placements. Most named objects: "
               f"{top}.", 9.5)
        d.text("Experimental and not validated: the open vocabulary detector (OWLv2) often names the same tool in every frame, "
               "and on the held out labels none of the events matched a person's marks within 1 s. The full list is in the "
               "app (Results, Tools).", 8.5, color=GREY)
    else:
        d.text("This run has no tool events (measurements v2).", 9, color=GREY)

    # --- 6 notes and limits ---------------------------------------------------------------------------------------------
    d.heading("6  Notes and limits")
    d.subheading("Validation status")
    for line in ("Phases: 93.20 % frame accuracy on the one QiSens video (two annotators agree 98.49 %); a development result "
                 "on that video, robust over 33 variants; 13 of 14 public railway clips classified correctly.",
                 "Measurements: waist bending and wrist keypoints validated on public COCO photos, not factory footage; gaze "
                 "(v2) meets its target on held out frames; two hands, tool pickup and placement miss; the walking path "
                 "is not validated. One annotator for the measurements.",
                 "Details: docs_team/validation_report.md."):
        d.text("• " + line, 8.5, indent=0.0, gap=0.02)
    d.subheading("Notices of this run")
    notices = rep.get("notices") or []
    if notices:                                          # one row per code: how often, and its first text
        groups: dict[tuple, list] = {}
        for n in notices:
            groups.setdefault((n.get("stage", ""), n.get("code", "")), []).append(n.get("text", ""))
        d.table(["Stage", "Code", "Times", "Notice (first of them)"],
                [[st, code, len(txt), txt[0]] for (st, code), txt in groups.items()][:20], [1.1, 1.1, 0.7, 5.1], size=7.5,
                num={2})
    else:
        d.text("None.", 9, color=GREY)
    pv = rep.get("provenance") or {}
    gpu = pv.get("gpu")
    gpu = gpu.get("name") if isinstance(gpu, dict) else gpu
    bits = [f"code {str(pv[k])[:10]}" for k in ("run_commit", "export_commit") if pv.get(k)][:1]
    bits += [f"GPU {gpu}"] if gpu else []
    bits += [f"{x['role']} {Path(str(x['file'])).name}" for x in pv.get("models", [])]
    d.text("Provenance: " + "; ".join(bits) + ".", 7, color=GREY)

    # --- appendix A: the metrics ------------------------------------------------------------------------------------------
    d.new_page()
    d.heading("Appendix A  Motion metrics per step")
    d.text("Every value with its coverage (the share of frames that had the keypoints it needs) and its flags.", 8.5, color=GREY)
    rows = [[r.get("step", ""), r.get("label", ""), r.get("metric", ""), "" if r.get("value") in (None, "") else
             (f"{_num(r['value']):.3g}" if _num(r["value"]) is not None else r["value"]), r.get("unit", ""),
             "" if r.get("coverage") in (None, "") else (f"{100 * _num(r['coverage']):.0f} %" if _num(r["coverage"]) is not None else ""),
             r.get("flags", "")] for r in rep["metrics"]]
    d.table(["Step", "Phase", "Metric", "Value", "Unit", "Coverage", "Flags"], rows, [0.6, 2.4, 2.2, 1.0, 0.8, 1.0, 1.6],
            size=7.5, num={3, 5})

    footer = (f"Run {rep['run_id']}  ·  generated {(rep['timestamps'].get('exported_utc') or '')[:10]}  ·  "
              "Confidential, QiSens")
    return d.render(path, {"Title": f"AssemblyVision Motion Analysis Report {rep['run_id']} rev {rev['number']}",
                           "Creator": "AssemblyVision", "Author": "AssemblyVision"}, footer)
