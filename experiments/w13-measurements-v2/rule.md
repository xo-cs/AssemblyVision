# Measurements v2 rule (written 2026-11-30, before any v2 code or score)

**Goal.** Improve four measurements that missed their targets in v1 (docs_team/validation_report.md, section 5): #7 tool
pickup, #8 object placement, #9 two hand cooperation, #10 gaze. Asked by Khurshid on 2026-11-30.

**Unchanged:** the segmentation, #1 and #2, and the method of tag validation-freeze-1 (tools/freeze.py --check must pass).
The v2 code lives in new files; v1 stays available and its results stay in the report as they are. The targets are the ones
frozen on 2026-11-26.

## Methods (fixed here; only the settings listed under "tuned" may change during development)

- **#7 and #8:** an open vocabulary detector, OWLv2 (google/owlv2-base-patch16-ensemble, Apache 2.0, local, GPU1), at 5 frames
  per second on a crop around the tracked worker's hands, with the names of a tool and part vocabulary
  (code/configs/tool_vocab.toml, editable by the customer). An object is **held** while its box stays near a wrist (distance in
  torso lengths, with hysteresis and a minimum duration). **Pickup** = holding of a tool class starts. **Placement** = a hand
  releases an object that then stays still. Optional check: Qwen3 VL looks at about 1 s around each candidate and drops it when
  it says that no object was picked up or put down.
- **#9 and #10:** the local Qwen3 VL 8B (llama.cpp, GPU1) at 1 frame per second, with a crop of the worker and the full frame,
  answering in constrained JSON: gaze in {towards the hands or the work, left, right, up, away from the camera, cannot see};
  both hands doing the task in {yes, no, cannot see}, with the definition of the Labels page. When the VLM says cannot see, the
  v1 keypoint method answers.

**Tuned during development** (and nothing else): the OWLv2 score threshold, the hold distance, the hysteresis and minimum hold
time, the release stillness, whether the VLM check of candidates is on, and the VLM prompt wording (not its answer set).

## Data: development and held out

- **Dev set:** the existing labels of Khurshid (30 frames of the "Frames" task; the events clip 421 to 541 s). Khurshid may run
  the dev scorer **at most 3 times** while the settings are tuned; the scorer logs every dev run in this folder
  (dev_scores.jsonl, summary numbers only) and refuses a fourth.
- **Freeze:** after tuning, the v2 settings are fixed and committed, and the git tag **measurements-v2-freeze** is made (local;
  Khurshid pushes it).
- **Held out set,** only after the tag exists, Labels page, Khurshid only:
  - **Frames v2:** 30 new frames with a new fixed seed (20261130), none of the earlier 100 frames, evenly over the phases
    (6 per phase), frames with a tracked worker only.
  - **Events v2:** a new 2 minute clip, not overlapping 421 to 541 s, chosen by a label free rule: of all 2 minute windows
    (10 s steps) that do not overlap 421 to 541 s, the one with the largest share of periodic 10 s windows by the wrist
    autocorrelation of the repetition metric (motion.acf_period, the same lags and threshold), so that #4 repetition has
    several cycles. A tie goes to the earliest window.
- **Reported result:** the held out scores. Dev scores are reported only as "seen during development".

## Measures and targets (unchanged)

#7 and #8: events within 1 s, recall and precision at least 0.70. #9: agreement at least 75 %. #10: agreement at least 70 %.
#4 (repetition) is scored with the v2 clip as F1 (target at least 0.70). The table shows v1 and v2 side by side on the same labels.

## Limits known in advance

One annotator; one video; a held out set of 30 frames and one 2 minute clip is small (one frame is about 3 points). The VLM
answers about gaze and hands may share errors with the person, since both look at the same frames.

## Amendment 1 (2026-11-30, after dev score 1, before the v2 recompute and dev score 2)

Dev score 1 (logged): #9 v2 0.815, #10 v2 0.667, #7 and #8 v2 no system event in the dev clip. Decided by Khurshid.

**Dev score 2 reports several variants as separate rows; it counts as one dev score** (the limit of 3 stays). The
variants are computed in one recompute of measures_v2 with --variants; the frames and events of every variant are stored.

- Tool events (#7, #8): **current** (OWLv2 threshold 0.20, the 1 s check: four hand crops over about 1 s);
  **(a)** no VLM check; **(b)** a before and after check: two hand crops about 0.5 s before and after the candidate
  (the 5 frames per second samples at 0.6 s), "Is the hand empty in the first image and holding an object in the
  second?" for a pickup, "Is an object in the hand in the first image and released in the second?" for a placement;
  **(c)** the OWLv2 threshold one step (0.05) lower, 0.15, with the current check.
- Gaze and both hands (#9, #10), asked at the label frames: **(d)** current (worker crop and full frame, 448 px);
  **(e)** as (d) plus a third image, an upscaled crop around the head and both hands; **(f)** the speed setting: the
  full frame at 256 px instead of 448 px (the worker crop stays at 448 px).

**Speed changes that apply to every variant:** the video is decoded in its own thread; OWLv2 runs only on the 5 frames per
second samples where a wrist moves (wrist speed relative to the hip at or above 0.3 torso lengths per second, the v1
motion.hand_active, within 0.4 s of the sample); the other samples keep the holding state of the samples around them.
Gaze and both hands were already one VLM call per frame.

After dev score 2 Khurshid picks one tool variant and one gaze variant; the settings are fixed, committed and tagged
(measurements-v2-freeze) before the held out labels exist.

## Decision after dev score 2 (2026-11-30, Khurshid; dev score 3 stays unused)

Frozen v2 settings (code/configs/measures_v2.toml at the tag measurements-v2-freeze):
- **Tool events: variant (a)**, no VLM check, OWLv2 threshold 0.20. Why: (a) is the only tool variant with any matched
  event on the dev clip. The diagnostics show OWLv2 naming "wrench" about 3 times per frame, so the tool events stay
  **experimental**, marked as such in the app and the PDF report.
- **Gaze and both hands: variant (e)**, the worker crop and the full frame at 448 px plus an upscaled crop of the head and
  both hands. Why: gaze agreement on the dev frames 0.708 against 0.667 for (d).
- **Per phase shares** of gaze and both hands from one answer every 2 s (vlm_fps 0.5); the labelled frames are always asked,
  and only the regular answers count in the shares.

The targets and the 1 s event tolerance stay unchanged. The reported v2 result is the score on the held out labels
(Frames v2, Events v2), made after the tag; dev scores 1 and 2 are "seen during development".
