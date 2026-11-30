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
| Input | 1080p, 60 fps clips cut from one fixed-camera stage performance; 30 s each (clips A–D), demo2 is 28 s |

## Results per clip

Latency is the per-frame time from reading a frame to writing the output frame. Frames that run pose detection are slow and the others are cheap, so the median over all frames is lower than the detection cost.

| Run | Frames | FPS | Latency median / p95 (ms) | Detection median / p95 (ms) | Zoom median (range) |
|---|---:|---:|---:|---:|---|
| clip A: 5 dancers, warm / white spotlights | 1800 | 5.77 | 144 / 430 | 292 / 469 | 2.14 (1.22–2.30) |
| clip B: 8 dancers, then solo + 2 kneeling | 1800 | 5.68 | 227 / 428 | 298 / 457 | 1.48 (1.12–2.12) |
| clip C: 6 dancers, blue light | 1800 | 4.62 | 168 / 680 | 311 / 690 | 2.15 (1.22–2.30) |
| clip D: 7 dancers, purple backlight | 1800 | 5.30 | 156 / 499 | 307 / 585 | 1.97 (1.22–2.23) |
| demo2: 5 dancers, same group, earlier segment (28 s) | 1703 | 5.78 | 260 / 435 | 286 / 472 | 2.15 (1.22–2.30) |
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

### Against the targets

| Metric | CPU prototype | UGen300 (1.5 A, reduced mode, async) | Stage II target |
|---|---|---|---|
| Throughput at 1080p | 4.6–5.8 FPS | 61.4–65.9 FPS | ≥ 30 FPS |
| End-to-end latency | 144–260 ms median | 12–13 ms median, ≤ 17 ms p95 (+ ~33 ms pose age) | ≤ 100 ms |
| Detection per call | ~298 ms | ~32 ms on the NPU, overlapped | — |

The two backends use different pose models (YOLOX-m + RTMPose-m on CPU, YOLOv8m-pose on the NPU). On sampled clip A frames the median keypoint distance between them is 4–9 px at 1080p for matched dancers.

## Reproduce

```bash
# one run, per-stage timings written to a CSV
python src/main.py --input samples/clip_A_1m54.mp4 --view split --no-show \
  --set timings_csv=out/timings_clip_A.csv --output out/clip_A_split.mp4

# the benchmark script (framing only vs. framing + lighting, summary JSON / Markdown)
python scripts/benchmark.py --input samples/clip_A_1m54.mp4 --max-frames 600

# Stage II on the UGen300
python scripts/benchmark.py --backend hailo --input samples/clip_A_1m54.mp4 --pipelines full --max-frames 1800
# synchronous NPU calls instead of async
python scripts/benchmark.py --backend hailo --set hailo.async_infer=false --input samples/clip_A_1m54.mp4 --pipelines full --max-frames 1800
```

The Stage I per-clip table was produced from `src/main.py` runs, not from `scripts/benchmark.py`. The Stage II tables were produced with `scripts/benchmark.py`.

## What was and was not verified

- **Framing quality** was checked visually on sampled frames: 20 evenly spaced frames each for clips A and C, plus several full-resolution spot checks. No cut-off heads were found in those samples. This is not a frame-by-frame audit.
- **Lighting restoration** was not quantified on stage-wide footage. In clip comparisons about 1% of pixels changed noticeably, because the performers' faces are small and not over-exposed in these clips. The effect needs over-exposed, closer footage to be shown.
- **Known limit:** when a lead performer stands among side performers (clip B, second half), the crop stays wide. Lead-performer selection is planned for Stage II.
