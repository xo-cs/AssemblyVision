"""TC-MV2: the measurements v2 (Week 13, experiments/w13-measurements-v2/rule.md). CPU, no model, no video."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from assemblyvision import validation_labels as VL
from assemblyvision.analysis import measures_v2 as M
from assemblyvision.tools import measures_v2 as T
from assemblyvision.tools import run_full as RF
from assemblyvision.tools import score_measurements as SM

S = {"hold_dist_torso": 0.3, "hold_on_s": 0.4, "release_s": 0.4, "min_hold_s": 0.6, "still_torso": 0.2, "still_s": 1.0}


def sample(t, wrist, dets, torso=100.0):
    return {"t": t, "torso": torso, "wrists": {"left": wrist, "right": None}, "dets": dets}


class TestHolding(unittest.TestCase):
    def test_hysteresis_and_minimum(self):
        t = np.arange(0, 4.01, 0.2)
        held = ["wrench" if 0.6 <= x <= 2.6 else None for x in t]
        held[8] = None                                  # one missed sample inside does not end the holding
        h = M.holdings(t, held, S)
        self.assertEqual(len(h), 1)
        self.assertAlmostEqual(h[0]["start_s"], 0.6)
        self.assertAlmostEqual(h[0]["end_s"], 2.6)
        short = ["bolt" if 1.0 <= x <= 1.4 else None for x in t]
        self.assertEqual(M.holdings(t, short, S), [])  # shorter than min_hold_s

    def test_pickup_and_placement(self):
        box = [100, 100, 140, 140]
        smp = []
        for t in np.arange(0, 5.01, 0.2):
            t = round(float(t), 2)
            wrist = [120, 120] if 1.0 <= t <= 3.0 else [400, 400]
            smp.append(sample(t, wrist, [("wrench", box, 0.5)]))
        ev = M.events_from(smp, {"wrench"}, S)
        self.assertEqual([(e["kind"], e["t_s"], e["object"]) for e in ev], [("pickup", 1.0, "wrench"), ("placement", 3.0, "wrench")])

    def test_a_part_gives_no_pickup_and_a_moving_object_no_placement(self):
        smp = []
        for t in np.arange(0, 5.01, 0.2):
            t = round(float(t), 2)
            x = 100 + (80 * (t - 3.0) if t > 3.0 else 0)          # carried away after the release
            wrist = [120, 120] if 1.0 <= t <= 3.0 else [600, 600]
            smp.append(sample(t, wrist, [("bolt", [x, 100, x + 40, 140], 0.5)]))
        self.assertEqual(M.events_from(smp, {"wrench"}, S), [])

    def test_hands_box(self):
        xy = np.zeros((17, 2))
        valid = np.zeros(17, bool)
        self.assertIsNone(T.hands_box(xy, valid, 100.0, 1.0, 640, 480))
        xy[9], valid[9] = (300, 200), True
        self.assertEqual(T.hands_box(xy, valid, 100.0, 1.0, 640, 480), (200, 100, 400, 300))


class TestVocabularyAndPrompts(unittest.TestCase):
    def test_vocabulary_and_answer_sets(self):
        tools, parts = M.vocabulary()
        self.assertIn("torque wrench", tools)
        self.assertIn("brake shoe", parts)
        self.assertEqual(M.GAZE_SET, VL.GAZE2)                    # the Labels page answers
        self.assertEqual(M.HANDS_SET, VL.HANDS)
        for x in M.GAZE_SET:
            self.assertIn(x, M.gaze_hands_prompt())

    def test_settings_have_the_tuned_keys(self):
        s = M.settings()
        for k in ("owl_threshold", "hold_dist_torso", "hold_on_s", "release_s", "min_hold_s", "still_torso", "still_s", "verify_vlm"):
            self.assertIn(k, s)
        self.assertEqual(s["gpu"], 1)
        self.assertEqual(s["owl_fps"], 5.0)
        # frozen on 2026-11-30 (rule.md, decision after dev score 2)
        self.assertEqual((s["vlm_fps"], s["verify_vlm"], s["vlm_head_hands"], s["owl_threshold"], s["vlm_px"]),
                         (0.5, False, True, 0.2, 448))


class TestStoredResult(unittest.TestCase):
    REC = {"created_utc": "x", "candidates": 3, "dropped_by_vlm": 1,
           "events": [{"kind": "pickup", "hand": "left", "t_s": 5.0, "object": "wrench"},
                      {"kind": "placement", "hand": "left", "t_s": 25.0, "object": "cover"}],
           "frames": [{"t_s": 1.0, "gaze": M.GAZE_SET[0], "both_hands": "yes"},
                      {"t_s": 2.0, "gaze": "up", "both_hands": "no"},
                      {"t_s": 21.0, "gaze": "cannot see", "both_hands": None}]}

    def test_per_phase_and_report(self):
        steps = [{"label": "other", "start_s": 0, "end_s": 0.5}, {"label": "A", "start_s": 0.5, "end_s": 20},
                 {"label": "B", "start_s": 20, "end_s": 30}]
        p = M.per_phase(self.REC, steps)
        self.assertEqual([x["phase"] for x in p], ["A", "B"])
        self.assertEqual((p[0]["gaze_work_share"], p[0]["both_hands_share"], p[0]["pickups"]), (0.5, 0.5, 1))
        self.assertEqual((p[1]["gaze_work_share"], p[1]["placements"]), (None, 1))
        text = "\n".join(M.report_lines(self.REC, steps))
        self.assertIn("2 (3 candidates", text)
        self.assertIn("wrench", text)


class TestHeldOut(unittest.TestCase):
    def test_tasks_only_after_the_tag_and_for_khurshid(self):
        with mock.patch.object(VL, "held_out_open", return_value=False):
            self.assertNotIn("frames_v2", VL.label_tasks("khurshid"))
        with mock.patch.object(VL, "held_out_open", return_value=True):
            self.assertIn("frames_v2", VL.label_tasks("khurshid"))
            self.assertIn("events_v2", VL.label_tasks("khurshid"))
            self.assertNotIn("frames_v2", VL.label_tasks("choi"))
        self.assertEqual(VL.kind_of("events_v2"), "events")
        self.assertEqual(VL.kind_of("frames"), "frames")

    def test_frames_v2_new_even_and_fixed(self):
        fps, frames = 10.0, np.arange(0, 5000)
        spans = [(f"P{i}", 100.0 * i, 100.0 * (i + 1)) for i in range(5)]
        old = set(range(0, 5000, 2))
        a = VL.frames_v2("run_x", frames, fps, spans, old)
        self.assertEqual(len(a), 30)
        self.assertTrue(all(it["frame"] % 2 for it in a))             # none of the earlier draw
        self.assertEqual({p: sum(it["phase"] == p for it in a) for p in ("P0", "P4")}, {"P0": 6, "P4": 6})
        self.assertEqual(a, VL.frames_v2("run_x", frames, fps, spans, old))

    def test_the_held_out_clip_avoids_the_dev_clip(self):
        seen = []

        def share(a, b):
            seen.append(a)
            return {380.0: 0.9, 300.0: 0.5, 290.0: 0.5}.get(a, 0.2)
        t, sc = VL.best_window(600.0, 120.0, share, VL.DEV_EVENTS_S)
        self.assertTrue(all(a + 120 <= 421 or a >= 541 for a in seen))
        self.assertNotIn(380.0, seen)                                  # 380 to 500 s overlaps the dev clip
        self.assertEqual((t, sc), (290.0, 0.5))                        # a tie goes to the earliest window
        self.assertEqual(VL.best_window(100.0, 120.0, share, VL.DEV_EVENTS_S), (None, -1.0))


class TestScorer(unittest.TestCase):
    def test_dev_limit_and_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "dev_scores.jsonl"
            with mock.patch.object(SM, "DEV_LOG", log):
                self.assertEqual(SM.dev_runs("r"), 0)
                log.write_text("\n".join(json.dumps({"run": r}) for r in ("r", "r", "q")) + "\n")
                self.assertEqual(SM.dev_runs("r"), 2)
                self.assertEqual(SM.dev_runs("q"), 1)

    def test_v2_rows_and_summary(self):
        r = {"annotators": {"khurshid": {"labels": 30, "told": 29, "scored": 25, "coverage": 0.86, "agreement": 0.72}},
             "v2": {"khurshid": {"labels": 30, "told": 29, "scored": 29, "coverage": 1.0, "agreement": 0.79}}}
        rows = SM.fmt_v2(9, r)
        self.assertEqual(rows[0][0], "current")
        self.assertEqual(rows[0][3], "meets the target")
        r2 = {**r, "v2_variants": {"e_head_hands_crop": {"khurshid": {**r["v2"]["khurshid"], "agreement": 0.5}}}}
        rows = SM.fmt_v2(9, r2)
        self.assertEqual([(x[0], x[3]) for x in rows], [("current", "meets the target"), ("e_head_hands_crop", "misses the target")])
        self.assertEqual(SM.summary_v2({"results": {"9": r2}})["9 v2 e_head_hands_crop khurshid"]["agreement"], 0.5)
        self.assertEqual(SM.fmt_v2(3, r), [])
        s = SM.summary_v2({"results": {"9": r}})
        self.assertEqual(s["9 v2 khurshid"]["agreement"], 0.79)
        self.assertEqual(s["9 v1 khurshid"]["agreement"], 0.72)
        self.assertNotIn("frame", json.dumps(s))

    def test_holdout_needs_the_tag(self):
        with mock.patch.object(VL, "held_out_open", return_value=False):
            self.assertIn("does not exist", SM.held_out_settings_ok({"settings": {}, "vocabulary": {}}))


class TestRunFull(unittest.TestCase):
    def test_args(self):
        argv = ["--source", "public", "--video", "v.mp4", "--run-id=run_x", "--gpu", "0"]
        self.assertEqual(RF._arg(argv, "--source"), "public")
        self.assertEqual(RF._arg(argv, "--run-id"), "run_x")
        self.assertIsNone(RF._arg(argv, "--gt"))


if __name__ == "__main__":
    unittest.main()
