# Benchmarks

Stage I numbers were measured on a PC **CPU**. Stage II numbers were measured on the same laptop with the ASUS UGen300 doing pose detection (`--backend hailo`), on the same clips; see [Stage II](#stage-ii-asus-ugen300).

## Test setup

| Item | Value |
|---|---|
| CPU | 11th Gen Intel Core i5-11320H @ 3.20 GHz (4 cores / 8 threads) |
| RAM | 8 GB |
| Accelerator | none used (onnxruntime `CPUExecutionProvider`) |
| Software | Python 3.12.3, rtmlib 0.0.16, onnxruntime 1.31.0 |
| Models | YOLOX-m (person detection) + RTMPose-m (17-point pose), `--mode balanced` |
| Settings | defaults from `configs/default.yaml`: pose every 2nd frame (`detect_every: 2`), inference long side 960 px, output 1920×1080 |
| Input | 1080p, 60 fps clips cut from one fixed-camera stage performance; 30 s each (clips A–D), demo2 is 28 s (an earlier segment of clip A's show; kept as measured in Stage I; not re-run in Stage II) |

## Results per clip

Latency is the per-frame time from reading a frame to writing the output frame. Frames that run pose detection are slow and the others are cheap, so the median over all frames is lower than the detection cost.

| Run | Frames | FPS | Latency median / p95 (ms) | Detection median / p95 (ms) | Zoom median (range) |
|---|---:|---:|---:|---:|---|
| clip A: 5 dancers, warm / white spotlights | 1800 | 5.77 | 144 / 430 | 292 / 469 | 2.14 (1.22–2.30) |
| clip B: 8 dancers, then solo + 2 kneeling | 1800 | 5.68 | 227 / 428 | 298 / 457 | 1.48 (1.12–2.12) |
| clip C: 6 dancers, blue light | 1800 | 4.62 | 168 / 680 | 311 / 690 | 2.15 (1.22–2.30) |
| clip D: 7 dancers, purple backlight | 1800 | 5.30 | 156 / 499 | 307 / 585 | 1.97 (1.22–2.23) |
| demo2: 5 dancers, same group as clip A, earlier segment (28 s; Stage I only) | 1703 | 5.78 | 260 / 435 | 286 / 472 | 2.15 (1.22–2.30) |
| live A (debug overlay on, 23 s) | 1380 | 5.48 | 160 / 457 | 293 / 478 | 2.21 (1.22–2.30) |

`demo1` (a 360p source upscaled to 1080p) ran at 3.99 FPS, but it ran while ffmpeg was cutting other clips on the same machine, so it is not comparable and is left out of the table.

## Where the time goes

Median per-stage time over all runs above:

| Stage | Median (ms) |
|---|---:|
| Person detection + pose (every 2nd frame) | 297.9 |
| Lighting restoration | 3.5 |
| Crop and upscale | 3.5 |
| Encode and write | 2.5 |
| Compose output view | 2.1 |
| Framing (target, virtual camera) | 0.2 |

Detection is about 95% of the per-frame cost, which is why it is the stage planned to move to the UGen300 NPU.

## Stage II: ASUS UGen300

Same laptop (i5-11320H, 8 GB), UGen300 on the laptop's only USB-C port. That port advertises **1.5 A**, so HailoRT runs the module in **reduced-performance mode**; these numbers are a lower bound. Model: `yolov8m_pose.hef` (Hailo Model Zoo v5.5.0, Hailo-10H), HailoRT 5.5.0, `detect_every: 2`, framing + lighting, output 1920×1080. Produced with `scripts/benchmark.py --backend hailo --pipelines full --max-frames 1800`; this excludes video encoding (about 2.5 ms per frame on the CPU runs above). Setup and architecture: [`ugen300.md`](ugen300.md).

**Async (default, `hailo.async_infer: true`):** each detect call submits the current frame to the NPU and returns the result of the previous detect frame, so the NPU works while the CPU renders the frames in between. The `detect` stage below is only the CPU part (letterbox, decode, NMS, waiting for a job that is usually already done).

| Run | Frames | FPS | Latency median / p95 (ms) | Detect stage median / p95 (ms) | Subject completeness | Smoothness | Mean zoom |
|---|---:|---:|---:|---:|---:|---:|---:|
| clip A | 1800 | 62.8 | 13 / 16 | 3.3 / 5.6 | 99.7% | 0.06 | 2.11 |
| clip B | 1800 | 61.4 | 13 / 17 | 3.2 / 5.6 | 97.0% | 0.11 | 1.55 |
| clip C | 1800 | 65.9 | 12 / 16 | 3.9 / 7.7 | 99.4% | 0.07 | 2.03 |
| clip D | 1800 | 63.9 | 12 / 17 | 3.6 / 6.4 | 99.6% | 0.13 | 1.92 |

**Synchronous (`hailo.async_infer: false`):** each detect call waits for its own frame.

| Run | Frames | FPS | Latency median / p95 (ms) | Detect stage median / p95 (ms) | Subject completeness | Smoothness | Mean zoom |
|---|---:|---:|---:|---:|---:|---:|---:|
| clip A | 1800 | 33.6 | 31 / 44 | 31.9 / 33.1 | 99.7% | 0.06 | 2.11 |
| clip B | 1800 | 34.1 | 27 / 44 | 31.9 / 32.8 | 97.0% | 0.11 | 1.55 |
| clip C | 1800 | 34.9 | 26 / 43 | 32.0 / 32.9 | 99.4% | 0.07 | 2.03 |
| clip D | 1800 | 34.5 | 27 / 44 | 32.0 / 32.9 | 99.6% | 0.13 | 1.92 |

Framing quality (completeness, smoothness, zoom) is the same in both modes on the full clips. The cost of async is that the pose used for a frame is one detect cycle older: 2 source frames, about 33 ms on 60 fps footage. Latency above is per-frame processing time (frame read → output frame); adding that pose age, async is still well under the 100 ms target.

Model and mode comparison on clip A (first 600 frames, same settings):

| Model | Mode | Pipeline | FPS | Latency median / p95 (ms) | Detect stage median (ms) | Subject completeness |
|---|---|---|---:|---:|---:|---:|
| yolov8m_pose | sync | framing only | 36.9 | 25 / 41 | 32.1 | 99.2% |
| yolov8m_pose | sync | framing + lighting | 34.1 | 27 / 43 | 31.9 | 99.2% |
| yolov8m_pose | async | framing only | 72.9 | 10 / 17 | 5.9 | 99.2% |
| yolov8m_pose | async | framing + lighting | 64.6 | 12 / 17 | 3.6 | 99.2% |
| yolov8s_pose | sync | framing only | 40.7 | 22 / 36 | 28.0 | 98.7% |
| yolov8s_pose | sync | framing + lighting | 36.9 | 24 / 39 | 28.0 | 98.7% |
| yolov8s_pose | async | framing only | 76.9 | 10 / 14 | 4.5 | 98.7% |
| yolov8s_pose | async | framing + lighting | 62.9 | 13 / 16 | 3.0 | 98.7% |

`yolov8m_pose` is the default: with async the small model is no faster end to end, and its crop is less stable (smoothness 0.27 vs 0.13 on this segment).

Raw NPU throughput (`hailortcli run2`, 1.5 A): `yolov8m_pose` 58.9 FPS / 16.5 ms hardware latency, `yolov8s_pose` 126.7 FPS / 7.8 ms. A synchronous call takes ~32 ms, mostly USB round trip and scheduling rather than compute, which is why overlapping it with CPU work (async) nearly doubles throughput.

### Group framing (default since 2026-12-01)

On group choreography the crop above was tight: clip C (6 dancers in a line) at 2.03x mean zoom had the outermost dancers touching the crop edge and front-row feet on the bottom edge. Group mode: when the largest number of valid performers in the framing window (0.7 s) is at least `group_min_people` (4), the zoom cap drops to `group_zoom_max` (1.9x) and the side margin grows from 0.15 to `group_pad_side` (0.25) of the group width. The lead crop (1–2 performers) never uses group mode. Only CPU-side crop geometry changes; the pose path is the same.

Two new metrics, over frames with at least one valid performer, counting only performers with at least half of their visible keypoints inside the crop: **edge-tight** (a performer's keypoint box within 3% of the crop width of the left or right crop edge, ignoring a side where the crop already touches the frame border) and **foot-tight** (a box bottom within 2% of the crop height of the crop bottom). Both use the keypoint box, so hair, hands and shoes reach further out than measured.

**Choosing the values.** Detections from the UGen300 were saved for clips A–D plus unseen demo clips, then replayed on the CPU (crop only) for `group_zoom_max` ∈ {1.5, 1.7, 1.9} × `group_pad_side` ∈ {0.20, 0.25, 0.30}, plus two larger bottom margins. Values were picked on A/B/C; D and demo1 are reported as held out (a second demo clip, demo2, gave numbers identical to demo1, so it is not listed; it is an earlier segment of clip A's show, so it would not be independent anyway). Every group variant brought edge-tight to 0% on all five clips; the bottom-margin variants changed nothing. The choice between variants was made from screenshot grids (raw | before | after, 6 times per clip) of C, D and A: 1.7x looked too far away on C and A, 1.9x kept the group readable. A Gemini model shown the same PNG grids (screenshots only, used as a second opinion, not a measurement) picked the same variant.

| Clip | Mean zoom before → after | Edge-tight before → after |
|---|---|---|
| A | 2.11 → 1.71 | 3.2% → 0% |
| B | 1.55 → 1.41 | 0.6% → 0% |
| C | 2.03 → 1.66 | 5.9% → 0% |
| D (held out) | 1.92 → 1.75 | 1.8% → 0% |
| demo1 (held out) | 2.14 → 1.74 | 0.8% → 0% |

("before" is the CPU replay with group mode off.) Re-run on the UGen300 with group mode on (async, framing + lighting, 1800 frames, same setup as above):

| Run | Frames | FPS | Latency median / p95 (ms) | Detect stage median / p95 (ms) | Subject completeness | Smoothness | Mean zoom | Edge-tight | Foot-tight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clip A | 1800 | 61.6 | 13 / 16 | 3.1 / 4.9 | 100.0% | 0.08 | 1.71 | 0.0% | 0.0% |
| clip B | 1800 | 60.9 | 13 / 17 | 3.3 / 5.4 | 97.4% | 0.10 | 1.41 | 0.0% | 0.0% |
| clip C | 1800 | 68.0 | 12 / 15 | 3.9 / 6.6 | 100.0% | 0.08 | 1.65 | 0.0% | 0.0% |
| clip D | 1800 | 62.9 | 12 / 15 | 3.1 / 5.6 | 99.6% | 0.16 | 1.75 | 0.0% | 0.0% |

Throughput and latency are within run-to-run variation of the tables above (60.9–68.0 vs 61.4–65.9 FPS), as expected for a geometry-only change; the tables above and the README figures are kept from the earlier run. Limits: tuned on three clips and checked on three more; no footage with 8+ performers or strong depth yet.

### Against the targets

| Metric | CPU prototype | UGen300 (1.5 A, reduced mode, async) | Stage II target |
|---|---|---|---|
| Throughput at 1080p | 4.6–5.8 FPS | 61.4–65.9 FPS | ≥ 30 FPS |
| End-to-end latency | 144–260 ms median | 12–13 ms median, ≤ 17 ms p95 (+ ~33 ms pose age) | ≤ 100 ms |
| Detection per call | ~298 ms | ~32 ms on the NPU, overlapped | — |

The two backends use different pose models (YOLOX-m + RTMPose-m on CPU, YOLOv8m-pose on the NPU). On sampled clip A frames the median keypoint distance between them is 4–9 px at 1080p for matched dancers.

### Power (whole laptop, battery discharge)

Measured 2026-12-03 with [`scripts/measure_power.py`](../scripts/measure_power.py): clip A, 1800 frames per backend (1790 in the measured loop), on battery (every sample checked: no mains, status Discharging), other programs closed, screen brightness fixed. The summary is `out/power/summary.json` (`valid: true`).

| Phase | Mean power | Throughput | Energy per frame | Energy per frame above idle |
|---|---|---|---|---|
| Idle | 8.5 W | – | – | – |
| CPU prototype | 37.7 W | 5.8 FPS | 6.53 J | 5.06 J |
| UGen300 (1.5 A, reduced mode) | 37.5 W | 59.8 FPS | 0.63 J | 0.49 J |

Power is the steady-state mean over the measured loop; energy per frame is that power divided by the FPS. Including start-up and model load, the end-to-end figure is 6.51 J (CPU) vs 0.66 J (UGen300) per frame.

What this shows: for the same video the UGen300 run uses about **10x less energy per frame**, because it is about 10x faster at roughly the same total power draw. It does **not** show that the UGen300 draws less power than the CPU.

Limits:
- **Whole laptop, not the Hailo chip.** The number includes the CPU, screen, fans and the USB stick. `hailortcli measure-power` does not work on the USB stick, so the chip's own draw is unknown. No per-chip wattage (such as "2.5 W") is claimed anywhere.
- The UGen300 phase is not NPU-only: the host CPU still decodes, tracks, crops and encodes, which is probably why total power stays high. We did not check this.
- One run per backend, one clip, one laptop, 1.5 A reduced mode. Full-power (3 A) numbers are not measured. The UGen300 throughput here (59.8 FPS) is slightly below the 61.4–65.9 FPS in the tables above; we did not investigate the difference.

## Stage II experiment: lead-performer selection (off by default)

`framing.lead_enabled: false` is the default. With it off, the framing code path and the crop are unchanged; the framing-quality numbers above were re-measured below and match (FPS and stage latency were not re-tabulated here). What did change for everyone: `scripts/benchmark.py` output gained fields (`per_second` and six `quality` keys in the JSON, Head-cut and Lead-active columns in the Markdown), `FrameResult` gained `lead_ids`, and the `framing.lead_*` parameters are validated even when the flag is off (the defaults are valid). When it is on, `src/framing/lead.py` picks one or two performers who move clearly more than everyone else and frames only them:

- **Motion energy** per track: mean keypoint displacement against the detection ~0.25 s earlier (`lead_lag_s`), divided by box height and elapsed time (body heights per second), averaged over 1 s. Adjacent detections were not usable: on these clips keypoint jitter alone gives 0.5–0.9 body heights/s for performers who are standing still, as much as real motion.
- **Score** per person: energy / (median energy of everyone else + `lead_min_energy`). A solo dancer or a duo among still side performers scores high; a group dancing together scores about 1.
- **Hysteresis per person:** score ≥ `lead_ratio_on` for `lead_on_s` → lead; score < `lead_ratio_off` for `lead_off_s` (and at least `lead_min_hold_s` as lead) → back. A lead who is not detected, or not a valid performer in that detection (fewer than 5 visible keypoints or shorter than `min_person_h`), drops out at once. With 1–`lead_max_group` leads, and fewer leads than valid performers, the crop frames only them; otherwise it frames everyone, and while it does, time as lead is not counted toward `lead_min_hold_s`.

Parameters: `lead_lag_s 0.25`, `lead_window_s 1.0`, `lead_min_energy 0.15`, `lead_ratio_on 1.6`, `lead_ratio_off 1.2`, `lead_on_s 1.0`, `lead_off_s 1.5`, `lead_min_hold_s 2.0`, `lead_max_group 2`.
**Calibration:** detections from all three clips were replayed offline. The highest per-person score held for 1 s was 1.20 on clip A, 1.31 on clip C and 2.85 on clip B, so `lead_ratio_on` was set to 1.6, above A and C with some margin. These thresholds were chosen with clip B in view, and A and C were the negative set used to place `lead_ratio_on`, so "A and C do not fire" below is a calibration result, not an independent test. They have not been tested on other footage.

Same setup as the Stage II tables (UGen300, async, `--pipelines full --max-frames 1800`), off and on run back to back:

| Clip | Lead | Subject completeness (all performers) | Lead completeness | Head-cut | Smoothness | Mean zoom | Median zoom | Lead active |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B | off | 97.0% | — | 0.1% | 0.11 | 1.55x | 1.44x | 0% |
| B | on | 83.8% | 99.3% | 0.8% | 0.16 | 1.70x | 1.93x | 15.3% |
| A | off | 99.7% | — | 0.0% | 0.06 | 2.11x | 2.15x | 0% |
| A | on | 99.7% | — | 0.0% | 0.06 | 2.11x | 2.15x | 0% |
| C | off | 99.4% | — | 0.0% | 0.07 | 2.03x | 2.14x | 0% |
| C | on | 99.4% | — | 0.0% | 0.07 | 2.03x | 2.14x | 0% |

All three clips were re-run after the review fixes (time tolerance, hold timer, head-cut edges). On clip C the off and on runs are identical (same per-second zoom, lead active 0%).

The table and bullets in this section were measured before group framing. Re-run with group framing on (same setup): clip B with the lead on is unchanged where it matters — lead active 15.3%, lead completeness 99.3%, head-cut 0.7% — with mean zoom 1.56x (was 1.70x) because the wide group shots are now looser; clips A and C still never activate the lead. With `sensitive`: clip B 1.81x mean zoom, lead completeness 99.7%, lead active 34.9%; clip C still falsely triggers at 16–18 s (lead active 6.7%, head-cut 1.1%, completeness 95.4%).

- **Clip B, whole clip (primary result):** the lead is active 15.3% of frames, all between 18 s and 24 s, when a duo dances in the centre while four performers crouch at the sides. Mean zoom over the clip goes from 1.55x to 1.70x. The duo stays complete (99.3%). Subject completeness over all performers drops to 83.8% because the crouching side performers are left out on purpose. Head-cut rises from 0.1% to 0.8% of frames with valid performers, and smoothness from 0.11 to 0.16 (the extra zoom in and out).
- **Clip B, featured window (defined without the feature):** a "featured" second is one where the stage has a solo or duo among side performers. Rule, applied to the pose + tracker detections alone (the same with the flag on or off): a detection is featured if it has at least 3 valid performers and only 1–2 of them stand (box height ≥ 80% of the tallest valid box); a second is featured if ≥ 90% of its detections are. This gives 14–24 s (14.0–25.0 s, 660 frames): one standing performer at 14–16 s, two at 17–24 s. 0.85 instead of 0.8 gives the same seconds; 0.75 drops 14, 20 and 21 s. Frames at 13.5–26.5 s were checked by eye and agree (soloist, then duo, then the group stands up at 25–26 s). Over the window, mean zoom goes from **1.13x to 1.54x** and the lead is active 41.8% of frames: 1.13x → 1.69x (57.5% active) over the duo seconds, unchanged 1.13x (0% active) over the solo seconds. Zoom peaks at 2.26–2.29x at 20–22 s.
- **Clips A and C** (group choreography, also the calibration negative set): the lead never activates, and the output is identical to the flag-off run.
- **Not solved:** from about 13.5 s to 17 s on clip B a soloist stands almost still in the spotlight while the side performers move more. Motion alone cannot find this lead, so the crop stays wide (1.13x). Light or position cues would be needed for this case.
- **Sensitive preset (posture cue, `configs/presets/sensitive.yaml`, off by default):** adds `framing.lead_posture` — when at least 3 valid performers are on stage and only 1–2 of them stand (box height ≥ `lead_stand_ratio` 0.8 × the tallest box), the standing ones also count as leads, and `lead_ratio_on` drops to 1.3. Same UGen300 setup, 1800 frames:

  | Clip | Preset | Subject completeness | Lead completeness | Head-cut | Smoothness | Mean zoom | Lead active |
  |---|---|---:|---:|---:|---:|---:|---:|
  | B | normal | 83.8% | 99.3% | 0.8% | 0.16 | 1.70x | 15.3% |
  | B | sensitive | 64.4% | 99.7% | 0.7% | 0.16 | 1.93x | 34.9% |
  | A | sensitive | 99.7% | — | 0.0% | 0.06 | 2.11x | 0% |
  | C | sensitive | 92.8% | 100% | 1.9% | 0.12 | 2.05x | 6.7% |

  On clip B the lead turns on at 15 s (about 1 s after the soloist is alone, `lead_on_s`); per-second zoom is 2.19x at 16 s and 2.30x from 17 s to 24 s (normal: 1.13x until 18 s). Frames at 16.5, 20.5 and 24.5 s were checked by eye: soloist, then duo. **False trigger on clip C at 16–18 s:** the group stands in a line and performers further back have shorter boxes, so a subset is framed and others are cut (head-cut 1.9%). Box height is not a reliable "standing" cue when performers are at different depths. This preset is meant for segments picked by a person (director-assisted, offline), not for fully automatic use.
- Head-cut metric (`QualityMetrics`): the denominator is frames with at least one valid performer, not all frames. A frame counts if any performer with at least half of their visible keypoints inside the crop has a head keypoint (nose, eyes, ears) outside the crop to the left, right or bottom, or a head top (highest head keypoint − 8% of box height, clamped to the top of the source frame) above the crop. Performers mostly outside the crop are ignored; side performers half inside a lead crop do count. Lead completeness: frames with a lead whose visible keypoints are all inside the crop. Per-second zoom, lead share and frame count are in the summary JSON (`per_second`).
- Sampled replay frames of clip B at 19.5 / 20.5 / 21.5 / 22.5 s were checked by eye: the two centre dancers were chosen, and no side performer was chosen.

## Director-assisted mode (offline, not real-time)

This is a separate, optional post-production tool (`scripts/director_cut.py`). **None of the real-time UGen300 numbers above apply to it.** A person picks which framing preset (`wide`, `normal`, `sensitive`) to use for each time segment, and the virtual camera blends between them.

1. `detect` runs pose estimation once on the UGen300 and saves the raw detections (one record per NPU call, so the async one-frame delay is kept). Clip B, 1800 frames: 17 s, about 106 frames/s with `detect_every=2`.
2. `preview` replays the saved detections on the CPU through all three presets, then writes a side-by-side video, a per-second zoom/lead timeline, and a `segments.yaml` template. Suggested segments in the template are commented out, so nothing is applied until a person picks it.
3. `render --segments segments.yaml` writes the final video. All presets run on every frame, so a preset that is switched in already has its lead selection warmed up. At a switch the target is linearly blended over `transition_s` (0.5 s), and one `VirtualCamera` follows it with its normal speed and acceleration caps. Every frame carries a fixed "director-assisted (offline)" label.

Replays are deterministic: on clip B the replayed `normal` and `sensitive` per-second zoom match the live UGen300 runs in the section above (e.g. sensitive 2.19x at 16 s and 2.30x at 17 s; normal 2.26–2.29x at 20–22 s), and the whole-clip summaries match too (wide 1.55x / head-cut 0.1%; normal 1.70x / 83.8% / 0.8% / lead 15.3%; sensitive 1.93x / 64.4% / 0.7% / lead 34.9%).

**Clip B, `default: normal` plus `{start: 14, end: 19, preset: sensitive}`** (1800 frames, lighting on):

| Run | Subject completeness | Lead completeness | Head-cut | Smoothness | Mean zoom | Lead active |
|---|---:|---:|---:|---:|---:|---:|
| normal only (automatic) | 83.8% | 99.3% | 0.8% | 0.16 | 1.70x | 15.3% |
| director cut | 71.8% | 99.6% | 1.3% | 0.19 | 1.83x | 27.3% |

- Per-second zoom: 1.13x at 14 s, 1.19x at 15 s, 2.19x at 16 s, 2.30x at 17–18 s, then 2.01x at 19 s (switch back to `normal`, whose lead is only just turning on) and 2.27–2.29x at 20–22 s.
- Largest camera step per frame over the whole render: pan 0.0087 W (cap 0.028 W), zoom 0.0150 W (equal to the `max_zoom` cap), so the switches do not jump.
- Frames at 13.9, 14.6, 16.5, 18.9, 19.6 and 21.0 s were checked by eye: wide group, soloist, soloist, duo, duo, duo.
- Choosing the segments is manual. `sensitive` gives false triggers on group choreography (clip C, 16–18 s, see above), so it is not used automatically.
- Re-rendered with group framing on (same segments): completeness 72.5%, lead completeness 99.6%, head-cut 1.1%, smoothness 0.18, mean zoom 1.70x, lead active 27.3%; per-second zoom 1.07x at 13–14 s, 2.14x at 16 s, 2.30x at 17–18 s, 1.94x at 19 s, 2.27–2.29x at 20–22 s. Edge-tight is 6.1%: in lead crops the side performers are cut on purpose.

**Follow one performer.** A segment can name one performer instead of a preset: `{start: 14, end: 30, follow: {id: 28}}` (track id, shown on the `raw (ids)` column of the preview and listed in `tracks.md` with first/last second and mean position), or `{start: 20, end: 30, follow: {at: 21.0, x: 820, y: 540}}` (the performer whose box contains that source-frame point at that time). The crop frames only that performer with the default preset's settings. The tracker sometimes gives the same dancer a new id (occlusion, crossing). When the followed id disappears, the follower hands over to a new id whose centre is within 0.6 × the target's height and whose height is within 40%. The reference height is the largest box of the last second, because the keypoint box shrinks while someone is being hidden. Ids that have been on screen together with the target for at least 0.5 s are never taken (they are other people); a new id seen only briefly with the target is allowed (the tracker often creates the new id 0.1 s before dropping the old one). With no handover for 2 s, the segment falls back to the default preset. Every pick, handover and give-up is written to `render_report.json` (`follow_events`), so a wrong handover can be fixed by adding a segment that re-picks the performer at that time.

- Clip B, follow the soloist (id 28) from 14 s to 30 s: handovers 28 → 41 at 20.0 s (after being hidden behind another dancer), 41 → 42 → 43 at 21.3–21.4 s, 43 → 49 at 26.9 s. Frames at 16, 20.5, 22, 24, 26 s were checked by eye and show the same dancer (grey-black striped shirt). The 26.9 s handover (distance 0.59 × height, just under the limit) looks right at 28 s but could not be confirmed at preview resolution.
- Clip C, follow the centre dancer (id 0) for 0–15 s and the rightmost (id 1) for 15–30 s: one handover, 0 → 9 at 7.4 s, checked by eye. Two problems were found on the way and fixed: with the last-frame height as reference the clip B handover at 20 s was rejected; and before the 0.5 s rule, clip C handed over to the dancer behind (id 10) because the new id 9 had briefly co-existed with id 0.
- Limit: performers in clip C are about 180 px tall in 1080p, so even at the 2.3x zoom cap the "follow" crop still contains the neighbours; it is centred on the performer rather than isolating them. Following is offline only and has been tried on these two clips.


## Reproduce

```bash
# one run, per-stage timings written to a CSV
python src/main.py --input samples/clip_A_1m54.mp4 --view split --no-show \
  --set timings_csv=out/timings_clip_A.csv --output out/clip_A_split.mp4

# the benchmark script (framing only vs. framing + lighting, summary JSON / Markdown)
python scripts/benchmark.py --input samples/clip_A_1m54.mp4 --max-frames 600

# Stage II on the UGen300
python scripts/benchmark.py --backend hailo --input samples/clip_A_1m54.mp4 --pipelines full --max-frames 1800
# lead-performer selection on (off by default)
python scripts/benchmark.py --backend hailo --input samples/clip_B_4m06.mp4 --pipelines full --max-frames 1800 --set framing.lead_enabled=true
# synchronous NPU calls instead of async
python scripts/benchmark.py --backend hailo --set hailo.async_infer=false --input samples/clip_A_1m54.mp4 --pipelines full --max-frames 1800
```

The Stage I per-clip table was produced from `src/main.py` runs, not from `scripts/benchmark.py`. The Stage II tables were produced with `scripts/benchmark.py`.

## What was and was not verified

- **Framing quality** was checked visually on sampled frames: 20 evenly spaced frames each for clips A and C, plus several full-resolution spot checks. No cut-off heads were found in those samples. This is not a frame-by-frame audit.
- **Lighting restoration** was not quantified on stage-wide footage. In clip comparisons about 1% of pixels changed noticeably, because the performers' faces are small and not over-exposed in these clips. The effect needs over-exposed, closer footage to be shown. A **synthetic** over-exposure test (real frames, artificial spotlight, original frame as ground truth) is in [`lighting_eval.md`](lighting_eval.md).
- **Known limit:** when a lead performer stands among side performers (clip B, second half), the default crop stays wide. Optional lead selection (`framing.lead_enabled`, off by default) zooms in on the duo at 18–24 s (1.13x → 1.69x over the duo seconds 17–24 s, peak 2.29x). It does not catch the near-still soloist at 14–16 s; see [the experiment above](#stage-ii-experiment-lead-performer-selection-off-by-default).
