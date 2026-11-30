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
