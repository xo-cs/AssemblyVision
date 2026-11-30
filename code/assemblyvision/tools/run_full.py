"""A full run with the measurements v2 (Week 13): tools/run_pose, plus tools/measures_v2 as soon as tracking is done.

    source ~/AssemblyVision/av.sh && cd ~/AssemblyVision/code
    python -m assemblyvision.tools.run_full --source SOURCE --video VIDEO --variant x --gpu 0 [run_pose options]

Takes the arguments of run_pose and runs it unchanged (the frozen pipeline). When the manifest says tracking is done, the
measures_v2 stage starts beside the remaining stages; it waits for the GPU1 lock, so it follows the VLM phase scores. The
interface uses this module as its worker. Writes <run>/run_full_timing.json (wall seconds of the pipeline, of the v2 stage
and of both); exits with run_pose's code (a failed v2 stage is logged, not a failed run).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..storage.files import REPO_ROOT


def _arg(argv: list[str], name: str) -> str | None:
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def _runs_dir(argv: list[str]) -> Path:
    from ..config import Config
    from ..storage.files import source_root
    return source_root(_arg(argv, "--source") or "public", Config.load()["paths"]) / "runs"


def _tracking_done(root: Path) -> bool:
    try:
        return json.loads((root / "manifest.json").read_text())["stages"]["tracking"]["status"] == "done"
    except (OSError, ValueError, KeyError):
        return False


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv or "--run" in argv:          # help, compare and rerun: run_pose alone
        return subprocess.call([sys.executable, "-m", "assemblyvision.tools.run_pose", *argv])
    run_id = _arg(argv, "--run-id")
    runs = _runs_dir(argv)
    before = set(os.listdir(runs)) if runs.is_dir() and run_id is None else set()
    t0 = time.monotonic()
    pose = subprocess.Popen([sys.executable, "-m", "assemblyvision.tools.run_pose", *argv])
    root, v2, t_pose, t_v2_start = None, None, None, None
    while True:
        code = pose.poll()
        if root is None:
            if run_id is not None:
                root = runs / run_id
            else:
                new = sorted(set(os.listdir(runs)) - before) if runs.is_dir() else []
                root = runs / new[-1] if new else None
        if v2 is None and root is not None and _tracking_done(root):
            t_v2_start = time.monotonic() - t0
            log = open(root / "log" / "measures_v2.out", "ab") if (root / "log").is_dir() else subprocess.DEVNULL
            v2 = subprocess.Popen([sys.executable, "-m", "assemblyvision.tools.measures_v2", "--run", str(root), "--force"],
                                  stdout=log, stderr=subprocess.STDOUT)
        if code is not None and t_pose is None:
            t_pose = time.monotonic() - t0
            if v2 is None:
                break                                  # the pipeline ended before tracking (failed): no v2 stage
        if t_pose is not None and (v2 is None or v2.poll() is not None):
            break
        time.sleep(1.0)
    total = time.monotonic() - t0
    rec = {"pipeline_s": round(t_pose, 1), "v2_started_s": None if t_v2_start is None else round(t_v2_start, 1),
           "v2_code": None if v2 is None else v2.returncode, "total_s": round(total, 1)}
    if root is not None and root.is_dir():
        (root / "run_full_timing.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"run_full: pipeline {rec['pipeline_s']} s, v2 stage from {rec['v2_started_s']} s, both done in {rec['total_s']} s "
          f"(v2 exit code {rec['v2_code']})")
    return pose.returncode


if __name__ == "__main__":
    sys.exit(main())
