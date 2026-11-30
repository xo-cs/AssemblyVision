# w13-measurements-v2: public test runs (development, no labels)

Rule: rule.md (committed before any v2 code). Settings: code/configs/measures_v2.toml; vocabulary: code/configs/tool_vocab.toml.
OWLv2: google/owlv2-base-patch16-ensemble at revision cfd3195ba4ea9592eec887ded089f4c08eff231d, Apache 2.0,
model.safetensors SHA256 e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7 (models/owlv2/SHA256SUMS_owlv2.txt).
VLM: the frozen Qwen3 VL 8B Q4_K_M of the pipeline (llama-server). All on GPU1 (RTX A4000); GPU0 not used.

## Run time of the v2 stage (public bogie montage process_480p30.mp4, 326 s, 854x480 at 30 fps)

| run | VLM slots | OWLv2 and decoding s | VLM after decoding s | stage total s | per second of video |
| --- | --- | --- | --- | --- | --- |
| run_20261025_063706_7fc4 | 4 (the setting) | 115.8 | 115.7 | 236.7 | 0.73 |
| run_20261025_063706_7fc4 | 8 | 116.3 | 105.2 | 226.7 | 0.70 |

8 slots save 4 % and change 17 of 325 VLM answers (parallel decoding is not bit identical), so 4 slots are kept.
Scaled to the 596 s flagship: about 430 s for the stage alone at 480p (a larger video decodes slower). The stage starts
when tracking is done (tools/run_full.py) and runs beside the remaining stages, so the new full run time is the time to
tracking plus the stage, not 258 s plus the stage. The QiSens number comes from Khurshid's run (command in the report).

## What the public runs show (no labels, so no accuracy)

- The clips are a montage; the workers mostly hold the same tool or part for many seconds, so the candidate pickups and
  placements come from detector flicker (crowbar 18, impact wrench 9, wrench 6 of 53 candidates). The VLM check dropped
  all 53 (inspected visually: the crops were correct and no hand picked up or put down anything in them).
- Gaze and both hands: 313 of 325 answers from the VLM, 12 from the keypoint fallback.

## Speed work of rule amendment 1 (2026-11-30, public runs, GPU1 only)

Decoding in its own thread; OWLv2 only on samples with a moving wrist (0.3 torso lengths/s within 0.4 s). The VLM was
already one call per frame for gaze and both hands. Time split: decode is the wall time of the reader thread (it waits when
the queue is full), OWLv2 the time inside the detector, VLM busy the time from the first to the last answer.

| run (video) | setting | stage s | decode s | OWLv2 s (samples) | VLM busy s (requests) | per second of video |
| --- | --- | --- | --- | --- | --- | --- |
| process_480p30, 326 s, 854x480 | before (one loop, OWLv2 on every sample) | 236.7 | 115.8 with OWLv2 | (1362) | 115.7 after decoding | 0.73 |
| process_480p30 | amendment 1 defaults (full frame 448 px, 1 per second) | 219.0 | 85.6 | 84.5 (1037) | 212.9 (364) | 0.67 |
| process_480p30 | full frame 256 px (variant (f)) | 200.2 | 84.5 | 83.6 (1037) | 194.6 (364) | 0.61 |
| process_480p30 | full frame 256 px, gaze and hands every 2 s (labelled frames always) | 142.4 | 84.7 | 84.3 (1037) | 136.6 (217) | 0.44 |
| joined train domain clips, 257 s, 1920x1080 | amendment 1 defaults | 204.3 | 100.9 | 97.8 (1104) | 198.6 (316) | 0.79 |

Alone on GPU1 (48 public frames, 4 slots): a gaze and hands request takes 0.46 s at 448 px for both images, 0.32 s with the
full frame at 256 px; OWLv2 handles 21 hand crops per second (full half precision is not faster). The stage is bound by
the VLM; at 5 samples per second OWLv2 alone needs about 0.26 s per second of video on GPU1, so 150 s for 596 s is not
reachable on one GPU with these models.

Answer changes on the public run (no labels, so no accuracy): with the same settings, parallel VLM slots alone change
14 of 325 answers; the 256 px full frame keeps 286 of 325 gaze and 275 of 325 both hands answers; the per phase both hands
shares move by up to 5 points (up to 11 points with one answer every 2 s). The moving wrist filter keeps 45 of the 53
earlier candidates within 1 s and finds 44 in all (no event survives the check in either case).

## Frozen settings (decision after dev score 2): stage time

| run (video) | stage s | decode s | OWLv2 s (samples) | VLM busy s | per second of video |
| --- | --- | --- | --- | --- | --- |
| process_480p30, 326 s, 854x480 | 158.1 | 84.8 | 84.3 (1037) | 152.9 | 0.49 |
| joined train domain clips, 257 s, 1920x1080 | 140.9 | 97.6 | 95.8 (1104) | 135.4 | 0.55 |

Estimate for the 596 s flagship: about 290 to 330 s, plus about 25 s for its 60 labelled frames (dev and held out).
