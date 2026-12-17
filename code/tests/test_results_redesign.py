"""TC-UI-RD: the Results redesign of 2026-12-04 (tool rows, filter tables, the fast start copy). CPU."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from assemblyvision.ui import faststart as FS
from assemblyvision.ui import views as v
from assemblyvision.ui.app import merge_hands


class ToolRowsTest(unittest.TestCase):
    def test_left_and_right_at_the_same_second_are_one_row(self):
        ev = [{"t_s": 10.2, "kind": "pickup", "object": "wrench", "hand": "left"},
              {"t_s": 10.4, "kind": "pickup", "object": "wrench", "hand": "right"},
              {"t_s": 10.3, "kind": "pickup", "object": "hammer", "hand": "right"},
              {"t_s": 12.0, "kind": "placement", "object": "wrench", "hand": "left"}]
        rows = merge_hands(ev)
        self.assertEqual([(r["t_s"], r["object"], r["hand"]) for r in rows],
                         [(10.2, "wrench", "left and right"), (10.3, "hammer", "right"), (12.0, "wrench", "left")])


class FilterTableTest(unittest.TestCase):
    def test_box_bar_and_row_attributes(self):
        h = v.filter_table(["A", "B"], [["x", "1"], ["y", "2"]], [{"tool": "wrench"}, {"tool": "hammer"}],
                           [("tool", "Tool", ["hammer", "wrench"])], "rows", search=True, extra="<a class='av-dl'>CSV</a>")
        for want in ("av-box", "av-scroll", "data-tool='wrench'", "data-f='tool'", "data-f='q'", "2 of 2 rows", "av-dl"):
            self.assertIn(want, h)
        self.assertNotIn("<table", v.filter_table(["A"], [], [], [], "rows"))

    def test_clip_player(self):
        h = v.clip_player("/f.mp4", 2.0, [(10.0, 12.0), (30.0, 31.0)])
        self.assertIn("#t=8.00", h)
        self.assertIn("data-seek='28.00'", h)
        self.assertIn("not available", v.clip_player(None, 0.0, [(1, 2)]))


class ReportNameTest(unittest.TestCase):
    def test_download_stem(self):
        from assemblyvision.output.report import download_stem
        rep = {"video": "Bogie line 3 (front).mp4", "source": "public", "run_id": "run_x",
               "timestamps": {"run_created_utc": "2026-10-25T06:37:06Z"}}
        self.assertEqual(download_stem(rep), "AssemblyVision_Report_Bogie_line_3_front_2026-10-25")
        self.assertEqual(download_stem({**rep, "video": "\u53f0\u8eca\u6574\u5099.mp4"}), "AssemblyVision_Report_run_x_2026-10-25")
        self.assertEqual(download_stem({**rep, "source": "qisens"}), "AssemblyVision_Report_run_x_2026-10-25")

    def test_text_wrap_counts_wide_characters(self):
        from assemblyvision.output.report_pdf import text_width, wrap
        self.assertGreater(text_width("\u53f0\u8eca", 10), text_width("ab", 10))
        self.assertTrue(all(text_width(x, 9) <= 200 for x in wrap("word " * 80, 9, 200)))


class FastStartTest(unittest.TestCase):
    def test_copy_has_the_index_first_and_the_original_is_kept(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("no ffmpeg")
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "raw.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10:duration=1",
                            "-pix_fmt", "yuv420p", str(src)], check=True)
            self.assertFalse(FS.moov_first(src))              # ffmpeg writes the index at the end by default
            before = src.read_bytes()
            dest = FS.target(Path(d))
            self.assertTrue(FS.make(src, dest))
            self.assertTrue(FS.moov_first(dest))
            self.assertEqual(src.read_bytes(), before)
            self.assertEqual(FS.copy_for(Path(d), src), dest)


if __name__ == "__main__":
    unittest.main()


class OneThreadPoseTest(unittest.TestCase):
    def test_every_call_runs_on_one_thread(self):
        import threading
        from assemblyvision.ui.live_warm import OneThreadPose
        seen = []

        class Fake:
            def predict(self, rgb):
                seen.append(threading.get_ident())
                return rgb.shape

            def release(self):
                seen.append("released")
        m = OneThreadPose(Fake, shapes=((4, 6),))
        out = []
        ths = [threading.Thread(target=lambda: out.append(m.predict(__import__("numpy").zeros((2, 3, 3))))) for _ in range(3)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(out, [(2, 3, 3)] * 3)
        self.assertEqual(len({x for x in seen}), 1)              # warm up and all predictions: the same thread
        m.release()
        self.assertEqual(seen[-1], "released")
