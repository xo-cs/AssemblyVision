"""A "fast start" copy of a run's raw video for the comparison mode (2026-12-04).

A browser can show the first frame of an mp4 only after it has read the file's index (the moov atom). The raw video of a
run (video/cfr.mp4, often a link to the original file) may have its index at the end, so the browser first has to fetch
the end of the file. copy_for() makes <run>/derived/cfr_faststart.mp4 once, with ffmpeg -c copy -movflags +faststart
(no re-encoding, the same frames, the index at the start), in a background thread; until it exists the original is used.
The original file is only read. The copy stays in the run's own data area.
"""
from __future__ import annotations

import struct
import subprocess
import threading
from pathlib import Path

NAME = "cfr_faststart.mp4"
_busy: set[str] = set()
_lock = threading.Lock()


def moov_first(path: Path) -> bool:
    """True when the moov atom comes before the mdat atom (top level atoms only; reads a few headers)."""
    try:
        with open(path, "rb") as f:
            pos = 0
            for _ in range(64):
                f.seek(pos)
                head = f.read(16)
                if len(head) < 8:
                    return False
                size, kind = struct.unpack(">I4s", head[:8])
                if size == 1:
                    size = struct.unpack(">Q", head[8:16])[0]
                elif size == 0:
                    return False
                if kind == b"moov":
                    return True
                if kind == b"mdat":
                    return False
                pos += size
    except OSError:
        return False
    return False


def target(root: Path) -> Path:
    return Path(root) / "derived" / NAME


def make(src: Path, dest: Path) -> bool:
    """ffmpeg remux into dest (through a temporary name); True when dest exists afterwards."""
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".part.mp4")
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0", "-c", "copy",
                        "-movflags", "+faststart", str(tmp)], capture_output=True)
    if r.returncode == 0 and moov_first(tmp):
        tmp.replace(dest)
        return True
    tmp.unlink(missing_ok=True)
    return False


def copy_for(root: Path, src: Path) -> Path:
    """The file the comparison mode should play: the original when its index is already at the start, else the fast
    start copy when it exists; otherwise the original, while the copy is made in the background."""
    dest = target(root)
    if dest.is_file():
        return dest
    if moov_first(src):
        return src
    key = str(dest)
    with _lock:
        if key in _busy:
            return src
        _busy.add(key)

    def work():
        try:
            make(src, dest)
        finally:
            with _lock:
                _busy.discard(key)
    threading.Thread(target=work, name="faststart", daemon=True).start()
    return src
