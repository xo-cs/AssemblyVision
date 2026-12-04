"""Report export of one run (Week 11): report.json, steps.csv, metrics.csv and report.pdf.

Everything is read from the run folder (manifest.json, steps.csv, metrics.csv, eval.json,
siglip.npz, vlm.npz) and written into <run>/export/rev<N>/, so a QiSens run's export stays
under data/qisens. Revision 0 is the run as the pipeline made it; a correction made in the
interface (ui/corrections.py) is a later revision with its own steps.csv and metrics.csv,
and the earlier revisions are never changed.

- Timestamps: the run's created and finished times, the export time.
- Phase confidence per step: the decoder's combination of the zero shot scores per frame,
  posterior(k) proportional to exp(sum over the sources of weight * log p_source(k)) (SigLIP
  through softmax(cosine / siglip_temp), the VLM probabilities as given), averaged over the
  frames of the step for its own phase. None when the run has no zero shot scores.
- Provenance: the git commit of the run (and of the export), the model files with SHA256,
  the configuration with its SHA256, the GPU, the library versions.
- Notices: every notice of the run.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..analysis.segmentation.base import source_label
from ..storage.files import REPO_ROOT, utc_now

SHA_CACHE = REPO_ROOT / "models" / ".sha256_cache.json"


def file_sha256(path: Path) -> str | None:
    """SHA256 of a file, cached by (path, size, mtime) in models/.sha256_cache.json."""
    if not path.is_file():
        return None
    st = path.stat()
    key = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    try:
        cache = json.loads(SHA_CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    if key not in cache:
        from ..experiments.provenance import sha256_file
        cache[key] = sha256_file(path)
        try:
            SHA_CACHE.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    return cache[key]


def models_used(manifest: dict) -> list[dict]:
    cfg = manifest.get("config", {})
    seg = cfg.get("seg_a", {})
    md = REPO_ROOT / cfg.get("paths", {}).get("models_dir", "models")
    out = [("pose", md / f"yolo26{manifest.get('variant', 'x')}-pose.pt")]
    if seg.get("embed_weight", 0) > 0 or seg.get("engine_b_weight", 0) > 0:
        out.append(("engine_b", md / cfg.get("engine_b", {}).get("model", "")))
    if seg.get("siglip_weight", 0) > 0 or seg.get("siglip_crop_weight", 0) > 0:
        out.append(("siglip", md / "siglip2/so400m-patch14-384/model.safetensors"))
    if seg.get("vlm_weight", 0) > 0:
        from ..analysis import vlm as V
        out += [("vlm", md / V.MODEL), ("vlm_mmproj", md / V.MMPROJ)]
    return [{"role": r, "file": str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else p.name,
             "sha256": file_sha256(p)} for r, p in out]


def provenance(manifest: dict) -> dict:
    from ..experiments.provenance import git_state
    cfg = manifest.get("config", {})
    run_prov = manifest.get("provenance", {})
    return {"run_commit": run_prov.get("git", {}).get("commit"), "run_dirty": run_prov.get("git", {}).get("dirty"),
            "export_commit": git_state(REPO_ROOT).get("commit"),
            "models": models_used(manifest),
            "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            "config": cfg, "gpu": {"index": manifest.get("gpu"), "name": run_prov.get("gpu_name"),
                                   "vlm_index": cfg.get("zero_shot", {}).get("vlm_gpu")
                                   if cfg.get("seg_a", {}).get("vlm_weight", 0) > 0 else None,
                                   "vlm_name": run_prov.get("vlm_gpu_name")},
            "versions": manifest.get("versions", {})}


def frame_posterior(manifest: dict, root: Path, K: int) -> np.ndarray | None:
    """[n_frames, K] posterior of the phases from the run's zero shot scores, or None."""
    from ..analysis.siglip import run_phase_scores
    cfg = manifest.get("config", {})
    seg = cfg.get("seg_a", {})
    if not any(seg.get(k, 0) > 0 for k in ("siglip_weight", "siglip_crop_weight", "vlm_weight")):
        return None
    cfr = manifest["ingest"]["cfr"]
    n, fps = int(cfr["frame_count"]), float(cfr["fps"])
    seg_k = {**seg, "other_class": False}
    zs = cfg.get("zero_shot", {})
    scores, _ = run_phase_scores(root, n, fps, seg_k, zs.get("vlm_file", "vlm.npz"), zs.get("siglip_file", "siglip.npz"))
    weights = {"siglip_full": seg["siglip_weight"], "siglip_crop": seg["siglip_crop_weight"], "vlm": seg["vlm_weight"]}
    total, any_src = np.zeros((n, K)), False
    for k, x in scores.items():
        if weights.get(k, 0) <= 0 or x.shape[1] != K:
            continue
        ok = np.isfinite(x).all(axis=1)
        if k.startswith("siglip"):
            z = np.where(ok[:, None], x, 0.0) / seg.get("siglip_temp", 0.01)
            z = np.exp(z - z.max(axis=1, keepdims=True))
            p = z / z.sum(axis=1, keepdims=True)
        else:
            p = np.where(ok[:, None], x, 1.0 / K)
            p = p / p.sum(axis=1, keepdims=True)
        total += weights[k] * np.log(np.clip(np.where(ok[:, None], p, 1.0 / K), 1e-9, 1.0))
        any_src = True
    if not any_src:
        return None
    total = np.exp(total - total.max(axis=1, keepdims=True))
    return total / total.sum(axis=1, keepdims=True)


def read_steps(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [{"step": int(r["step"]), "label": r["label"], "start_s": float(r["start_s"]), "end_s": float(r["end_s"]),
                 "source": r.get("source", ""), "score": None if r.get("score") in (None, "") else float(r["score"])}
                for r in csv.DictReader(f)]


def read_metrics(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def step_confidence(steps: list[dict], post: np.ndarray | None, vocab: list[str], fps: float) -> None:
    """Adds "phase_confidence" (0 to 1, or None) to each step in place. A step is matched to
    its phase by its label (a vocabulary name, or "Phase k" by position)."""
    for s in steps:
        k = vocab.index(s["label"]) if s["label"] in vocab else None
        if k is None and s["label"].startswith("Phase ") and s["label"][6:].isdigit():
            k = int(s["label"][6:]) - 1
        if post is None or k is None or not 0 <= k < post.shape[1]:
            s["phase_confidence"] = None
            continue
        a, b = int(round(s["start_s"] * fps)), int(round(s["end_s"] * fps))
        seg = post[a:max(b, a + 1), k]
        s["phase_confidence"] = round(float(seg.mean()), 3) if len(seg) else None


class NotWritable(PermissionError):
    """The run folder (or its export folder) cannot be written by this account."""


def _measures_v2(root: Path) -> dict | None:
    """The stored measurements v2 of the run (tools/measures_v2.py), or None."""
    from ..analysis.measures_v2 import load
    return load(root)


def check_writable(root: Path) -> None:
    """NotWritable with the owner and the fix, before anything is written. Run folders made by another
    account's app (the qisens1 copy writing into this data area) belong to that account; a default ACL
    on <area>/runs gives both accounts write access to new run folders, older ones need it once."""
    import os
    import pwd
    target = root / "export" if (root / "export").exists() else root
    if os.access(target, os.W_OK | os.X_OK):
        return
    try:
        owner = pwd.getpwuid(target.stat().st_uid).pw_name
    except (KeyError, OSError):
        owner = "another account"
    me = pwd.getpwuid(os.getuid()).pw_name
    raise NotWritable(f"This run folder belongs to the account {owner}, so the account {me} cannot write the report "
                      f"into it. Give {me} write access once: sudo setfacl -R -m u:{me}:rwX -m d:u:{me}:rwX {root}")


def next_revision(root: Path) -> int:
    d = root / "export"
    revs = [int(p.name[3:]) for p in d.glob("rev*") if p.name[3:].isdigit()] if d.is_dir() else []
    return max(revs) + 1 if revs else 0


def build(root: Path, steps_csv: Path | None = None, metrics_csv: Path | None = None,
          revision: dict | None = None) -> dict:
    """The report record of a run (revision: {"number", "based_on", "by", "note", "created_utc"})."""
    manifest = json.loads((root / "manifest.json").read_text())
    cfr = manifest.get("ingest", {}).get("cfr", {})
    fps = float(cfr.get("fps", 30.0))
    vocab = manifest.get("segmentation", {}).get("vocabulary") or \
        [d["name"] for d in manifest.get("config", {}).get("steps", {}).get("step", [])]
    steps = read_steps(steps_csv or root / "steps.csv")
    phases = [s for s in steps if s["label"] != "other"]
    post = frame_posterior(manifest, root, len(vocab)) if vocab else None
    step_confidence(steps, post, vocab, fps)
    ev = None
    if (root / "eval.json").is_file() and (revision is None or revision.get("number") == 0):   # eval of the run as computed
        e = json.loads((root / "eval.json").read_text())
        ev = {"gt_file": e.get("gt_file"), "metrics": e.get("metrics")}
    from . import extras as X
    try:
        extra = X.compute(root, steps_csv, metrics_csv)
        added = X.metric_rows(extra, manifest.get("run_id"))
    except (OSError, ValueError, KeyError) as e:                  # the report of the run itself never depends on these
        extra, added = {"cycles": [], "floor_path": [], "events": [], "event_rows": [], "suggestions": [],
                        "notes": [f"added measures not available ({type(e).__name__})"]}, []
    return {"report_version": 1, "run_id": manifest.get("run_id"), "source": manifest.get("source"),
            "video": Path(manifest.get("video", "")).name, "duration_s": cfr.get("duration_s"),
            "timestamps": {"run_created_utc": manifest.get("created_utc"), "run_finished_utc": manifest.get("finished_utc"),
                           "exported_utc": utc_now()},
            "revision": revision or {"number": 0, "based_on": None, "by": "pipeline", "note": "as computed"},
            "status": manifest.get("status"), "step_engine": manifest.get("config", {}).get("seg_a", {}).get("engine"),
            "effective_engine": source_label(next((s["source"] for s in phases), None)) or None,
            "steps": steps, "phases_found": len(phases), "phases_expected": len(vocab),
            "metrics": read_metrics(metrics_csv or root / "metrics.csv") + added, "extra": extra, "eval": ev,
            "measures_v2": _measures_v2(root),
            "notices": manifest.get("notices", []), "provenance": provenance(manifest)}


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: "" if r.get(c) is None else r.get(c) for c in cols})


CJK_FONT = "Noto Sans CJK JP"           # a system font of the server (/usr/share/fonts), only read


def cjk_font() -> str | None:
    """The CJK font, if Matplotlib can find it."""
    from matplotlib import font_manager
    return CJK_FONT if any(f.name == CJK_FONT for f in font_manager.fontManager.ttflist) else None


def video_title(rep: dict) -> str:
    """The video's name for the PDF: the file name, or, when it has characters no font here can show, a neutral title
    ("QiSens video (9.9 min)") so that no glyph is missing."""
    name = rep.get("video") or ""
    if name.isascii() or cjk_font():
        return name
    mins = f" ({float(rep['duration_s']) / 60:.1f} min)" if rep.get("duration_s") else ""
    return ("QiSens video" if rep.get("source") == "qisens" else "Video") + mins


def write_pdf(path: Path, rep: dict, root: Path) -> int:
    """The PDF report (output/report_pdf.py); returns its page count."""
    from .report_pdf import write
    return write(path, rep, root)


def download_stem(rep: dict) -> str:
    """AssemblyVision_Report_<video name or run label>_<YYYY-MM-DD>: safe characters only. A QiSens video's name is never
    used (the app never shows it), nor one with other than ASCII letters (Japanese names): the run ID instead."""
    import re
    name = Path(rep.get("video") or "").stem
    if rep.get("source") == "qisens" or not name or not name.isascii():
        name = rep.get("run_id") or "run"
    name = re.sub(r"[^A-Za-z0-9.-]+", "_", name).strip("._")[:60] or "run"
    day = (rep.get("timestamps", {}).get("run_created_utc") or rep.get("timestamps", {}).get("exported_utc") or "")[:10]
    return f"AssemblyVision_Report_{name}" + (f"_{day}" if re.fullmatch(r"\d{4}-\d{2}-\d{2}", day) else "")


DOWNLOADS = {"report.pdf": ".pdf", "report.json": ".json", "metrics.csv": ".csv", "steps.csv": "_steps.csv"}
LAYOUT = "2"                       # the PDF layout of output/report_pdf.py (2026-12-04); layout.txt in a revision folder
LAYOUT2_PDF = "report_layout2.pdf"


def current_pdf(out: Path) -> Path:
    """The revision's PDF in the current layout: report.pdf when it was made in it, else report_layout2.pdf, made once from
    the revision's report.json (the earlier report.pdf of the revision stays as it was)."""
    marker = out / "layout.txt"
    if marker.is_file() and marker.read_text().strip() == LAYOUT:
        return out / "report.pdf"
    pdf = out / LAYOUT2_PDF
    if not pdf.is_file():
        rep = json.loads((out / "report.json").read_text())
        tmp = out / (LAYOUT2_PDF + ".part")
        write_pdf(tmp, rep, out.parent.parent)
        tmp.replace(pdf)
    return pdf


def preview_pages(out: Path, pdf: Path, dpi: int = 110) -> list[Path]:
    """PNG pages of the PDF for the page's preview (pdftoppm), made once per revision and PDF; [] when it fails."""
    import subprocess
    d = out / "preview"
    stamp = d / "source.txt"
    key = f"{pdf.name} {pdf.stat().st_mtime_ns} {dpi}"
    if not (stamp.is_file() and stamp.read_text() == key):
        d.mkdir(exist_ok=True)
        for old in d.glob("page-*.png"):
            old.unlink()
        r = subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(pdf), str(d / "page")], capture_output=True)
        if r.returncode != 0:
            return []
        stamp.write_text(key)
    return sorted(d.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))


def make_downloads(out: Path, rep: dict | None = None, pdf: Path | None = None) -> dict[str, Path]:
    """<rev folder>/download/ with the report files under their download names (hard links, else copies); {kind: path}.
    pdf: the PDF to offer (default report.pdf)."""
    import os
    import shutil
    rep = rep or json.loads((out / "report.json").read_text())
    stem = download_stem(rep)
    d = out / "download"
    d.mkdir(exist_ok=True)
    got = {}
    for src, suffix in DOWNLOADS.items():
        path = (pdf or out / src) if src == "report.pdf" else out / src
        if not path.is_file():
            continue
        dest = d / f"{stem}{suffix}"
        if dest.exists() and src == "report.pdf" and dest.stat().st_ino != path.stat().st_ino and \
                dest.stat().st_mtime < path.stat().st_mtime:
            dest.unlink()                                # a newer layout of the PDF replaces the offered copy
        if not dest.exists():
            try:
                os.link(path, dest)
            except OSError:
                shutil.copy2(path, dest)
        got[src] = dest
    return got


STEP_COLS = ["step", "label", "start_s", "end_s", "source", "score", "phase_confidence"]
METRIC_COLS = ["segment_id", "step", "label", "start_s", "end_s", "metric", "value", "unit", "coverage", "flags"]


def export_run(root: Path, number: int | None = None, steps_csv: Path | None = None,
               metrics_csv: Path | None = None, revision: dict | None = None) -> Path:
    """Writes <root>/export/rev<N>/ (report.json, steps.csv, metrics.csv, report.pdf);
    an existing revision folder is never overwritten (FileExistsError)."""
    check_writable(root)
    number = next_revision(root) if number is None else number
    out = root / "export" / f"rev{number}"
    out.mkdir(parents=True, exist_ok=False)
    rev = dict(revision or {"number": number, "based_on": None, "by": "pipeline", "note": "as computed"})
    rev.setdefault("created_utc", utc_now())
    rev["number"] = number
    rep = build(root, steps_csv, metrics_csv, rev)
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    write_csv(out / "steps.csv", rep["steps"], STEP_COLS)
    write_csv(out / "metrics.csv", rep["metrics"], METRIC_COLS)
    write_pdf(out / "report.pdf", rep, root)
    (out / "layout.txt").write_text(LAYOUT + "\n")
    make_downloads(out, rep)
    return out
