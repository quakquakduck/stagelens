# StageLens — AI Edge Director for Stage Performances

> One fixed camera + one edge AI accelerator → near-professional stage footage, in real time, with no camera operator and no cloud.
>
> **Where we are:** in Stage II, on the ASUS UGen300 the full pipeline runs at **61–66 FPS at 1080p with ~12–13 ms median latency**, against 4.6–5.8 FPS on the CPU alone. Both Stage II targets (≥ 30 FPS, ≤ 100 ms) are met. These numbers were measured with the UGen300 on a 1.5 A USB-C port, where it runs in reduced-performance mode, so they are a lower bound.

![StageLens before/after](assets/before_after.gif)

*Left: raw fixed-camera footage. Right: StageLens output. Same clip, no operator.*

**Demo video:** [https://youtu.be/4q3YmasZdQc](https://youtu.be/4q3YmasZdQc)
**Slides:** [final deck (PDF)](docs/presentation/StageLens.pdf) · **Benchmarks:** [`docs/benchmarks.md`](docs/benchmarks.md)
**Competition:** 2026 ASUS UGen AI League — Creator AI × Battlefield Lightning (ASUS UGen300 AI Accelerator)

---

## Table of Contents

- [The Problem](#the-problem)
- [Our Solution](#our-solution)
- [Why Edge AI](#why-edge-ai)
- [System Architecture](#system-architecture)
- [Quick Start](#quick-start)
- [Project Status](#project-status)
- [Performance](#performance)
- [Models](#models)
- [Repository Structure](#repository-structure)
- [Roadmap](#roadmap)
- [Responsible Use](#responsible-use)
- [Team](#team)
- [License](#license)

---

## The Problem

School shows, dance studio recitals, club performances and small theater productions are almost always recorded the same way: **one camera, fixed at the back of the audience, pointed at the stage.** The result rarely looks like what the audience actually saw.

| Pain point | Why it happens | What viewers see |
|---|---|---|
| **Washed-out faces ("吃妝")** | Strong, flat front lighting + limited camera dynamic range | Over-exposed faces, makeup and facial expression lost |
| **Movements look small** | Long distance + wide angle + frontal view compresses depth | Dancers become tiny figures; big moves lose their impact |

For performers, this footage is often their portfolio — for school applications, auditions and social media. For organizers, it is promotional material. Yet most of these events cannot afford a professional camera operator, a multi-camera setup, or post-production.

Existing tools do not fit this scenario well: phone auto-framing is designed for a single person at close range, and PTZ auto-tracking cameras require replacing existing equipment. Neither is built for **strong stage light, long distance, multiple performers and full-body motion.**

## Our Solution

StageLens is an edge AI box that sits between an existing camera and the recorder/stream. It acts as a **virtual director**.

### Feature A — AI Auto-Framing

- Detects performers and estimates their full-body pose in every frame.
- Computes a target crop around the performer(s), widening for group formations and tightening on big movements (jumps, spins, extended limbs).
- Smooths the virtual camera path (EMA + dead-zone + speed limits) so the output feels like a human operator, not a jittery tracker.

### Feature B — Stage Lighting Restoration

- Locates faces and bodies, then applies **local** exposure and tone correction only to the performers — the set and stage lighting design are left untouched.
- Goal: **restore what the audience saw with their own eyes**, not beautify. No face reshaping, no skin smoothing, no makeup changes.

### How it is used

1. Connect the camera (HDMI capture card or USB) to the StageLens box.
2. Press start.
3. Record or stream the directed output. No operator needed.

## Why Edge AI

| Requirement | Why the cloud does not work well |
|---|---|
| **Real-time, low latency** | Auto-framing must react within frames; round-trips to the cloud add delay and jitter |
| **Works offline** | School halls and community venues often have no stable uplink for high-bitrate video |
| **Privacy** | Footage frequently contains students and minors; processing locally means raw video never leaves the venue |
| **Cost** | No per-minute cloud GPU fees; one-time hardware cost suitable for schools |

The ASUS UGen300 (Hailo-10H, up to 40 TOPS INT4, 8 GB dedicated memory, M.2 or USB) fits this exactly: it offloads person detection and pose estimation from the host CPU so a small, low-power box can run the full pipeline.

## System Architecture

![StageLens Stage II architecture](assets/figures/architecture.png)

<details><summary>Text version</summary>

```
 Camera ──► Capture (HDMI/USB) ──► Host PC / mini PC
                                       │
                         ┌─────────────┴──────────────┐
                         │      ASUS UGen300 (NPU)    │
                         │  YOLOv8m-pose (one call):  │
                         │  • Person boxes            │
                         │  • 17 pose keypoints       │
                         │  (segmentation: not used)  │
                         └─────────────┬──────────────┘
                                       │ boxes, keypoints
                         ┌─────────────┴──────────────┐
                         │        Host CPU            │
                         │  • Letterbox, decode + NMS │
                         │  • Tracking, framing logic │
                         │  • Local tone correction   │
                         │  • Overlay / encode        │
                         └─────────────┬──────────────┘
                                       ▼
                         Record (MP4) / display  (RTMP: planned)
```

</details>

**Pipeline per frame**

1. `capture` — read frame from camera, capture card or video file.
2. `detection` — person detection + pose keypoints.
3. `framing` — choose subject(s), compute target crop, smooth camera path, crop & upscale.
4. `lighting` — face/person mask → local exposure compression + contrast recovery (e.g. CLAHE on luminance within mask, feathered blend).
5. `overlay` — optional debug view: skeletons, boxes, crop window, FPS, latency.
6. `output` — write file or push stream.

The per-frame code lives in [`src/pipeline.py`](src/pipeline.py).

On the UGen300, inference is asynchronous by default: the NPU works on detect frame *n* while the CPU crops, restores and writes the frames in between, so the NPU round trip is hidden behind CPU work. The cost is that the pose used for a frame is one detect cycle older (about 33 ms on 60 fps footage with pose every 2nd frame). Details: [`docs/ugen300.md`](docs/ugen300.md).

## Quick Start

> StageLens runs on a regular PC (CPU) or on a PC with the ASUS UGen300 attached (`--backend hailo`, see [Running on the ASUS UGen300](#running-on-the-asus-ugen300)).

### Requirements

- Python 3.10+ (developed and tested on Ubuntu Linux with Python 3.12; other platforms are untested)
- Optional: NVIDIA GPU for faster prototyping (the CUDA path is not tested yet)
- `ffmpeg` on the PATH to keep the original audio (otherwise the bundled `imageio-ffmpeg` is used)

### Install

```bash
git clone https://github.com/quakquakduck/stagelens.git
cd stagelens
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
```

### Run

> No sample video is included (see [`samples/README.md`](samples/README.md)). Put any fixed-camera stage video in `samples/` first, for example as `samples/demo.mp4`. Best results: 1 to 6 performers, full bodies in frame, 1080p or better.

```bash
# Process a video file, show side-by-side debug view
python src/main.py --input samples/demo.mp4 --view split --debug

# Use a live camera (device 0) and save the directed output
python src/main.py --input 0 --output out/stage.mp4

# Only auto-framing, lighting restoration disabled
python src/main.py --input samples/demo.mp4 --no-lighting
```

### Main options

| Option | Default | Description |
|---|---|---|
| `--input` | — | Video file path or camera index |
| `--output` | none | Output video path |
| `--view` | `output` | `output`, `split` (raw vs. directed), or `debug` |
| `--debug` | off | Draw skeletons, boxes, crop window, FPS/latency |
| `--no-lighting` | off | Disable lighting restoration |
| `--backend` | `cpu` | Inference backend: `cpu`, `cuda`, or `hailo` (ASUS UGen300) |
| `--zoom-max` | `2.5` | Maximum virtual zoom factor |
| `--smooth` | `0.15` | Camera path smoothing (lower = smoother) |

### Running on the ASUS UGen300

Tested on Ubuntu (x86_64) with the UGen300 over USB-C. Full setup steps: [`docs/ugen300.md`](docs/ugen300.md).

1. Install **HailoRT 5.5.0** (runtime, USB driver and the `cp312` Python wheel) and update the stick's firmware to match (`sudo hailo_usb_loader fw-update`). Driver and firmware versions must match. Note that the ASUS UGen Utility (package 2.4.0-9) bundles HailoRT 5.3.0, so installing it would downgrade them.
2. Download the precompiled Hailo-10H models:
   ```bash
   python scripts/download_models.py --hailo    # models/hailo10h/yolov8m_pose.hef and yolov8s_pose.hef
   ```
3. Run with the Hailo backend:
   ```bash
   python src/main.py --backend hailo --input samples/demo.mp4 --view split
   # synchronous NPU calls instead of the default async mode
   python src/main.py --backend hailo --set hailo.async_infer=false --input samples/demo.mp4
   ```

To produce demo footage of the UGen300 in action in one command, run `scripts/record_demo.sh` (see [Recording the demo](docs/ugen300.md#recording-the-demo)).

Hailo options live under `hailo:` in [`configs/default.yaml`](configs/default.yaml). `hailo.async_infer` is `true` by default. An optional two-stage path, `hailo.model_family: yolox_rtmpose`, runs the Stage I YOLOX + RTMPose models on the NPU instead; it needs HEFs you compile yourself with the Hailo Dataflow Compiler (see [`docs/hailo_port.md`](docs/hailo_port.md)).

### Director-assisted cut (offline, optional)

The main demo is fully automatic and real-time. For post-production there is an offline tool: a person picks a framing preset per time segment (for example, the `sensitive` preset for a soloist who stands still) or names one performer to follow, and the virtual camera blends smoothly between segments. Detection runs once on the UGen300; previews and renders replay the saved detections on the CPU, so they are not real-time and the performance numbers below do not apply. Every rendered frame is labelled "director-assisted (offline)". Details and results: [Director-assisted mode](docs/benchmarks.md#director-assisted-mode-offline-not-real-time).

```bash
python scripts/director_cut.py detect  --input samples/clip.mp4 --backend hailo    # NPU, once
python scripts/director_cut.py preview --input samples/clip.mp4                    # 3 presets side by side + segments.yaml template
# edit out/director/clip/segments.yaml, e.g. segments: [{start: 14, end: 19, preset: sensitive}]
#   or follow one performer: [{start: 14, end: 30, follow: {id: 28}}]  (ids: preview's raw column / tracks.md)
python scripts/director_cut.py render  --input samples/clip.mp4 --segments out/director/clip/segments.yaml
# vertical 9:16 (e.g. one short per followed dancer); --review also writes raw + crop box next to the output
python scripts/director_cut.py render  --input samples/clip.mp4 --segments out/director/clip/segments.yaml \
    --output-size 1080x1920 --review
```

When a followed performer gets a new track id (occlusion, crossing), the handover checks position, height and, by default, torso clothing colour (`follow_color: true` in `segments.yaml`; `false` = position and height only). The colour cue and the vertical output are covered by unit tests; they have no measured results in `docs/benchmarks.md` yet.

## Project Status

| Component | Status |
|---|---|
| Video file input | ✅ Done |
| Live camera input | 🟨 Implemented, not yet tested with a camera |
| Pose estimation (PC, CPU) | ✅ Done (YOLOX + RTMPose via rtmlib / ONNX Runtime) |
| Pose estimation (PC, CUDA) | 🟨 Code path exists, not tested (CPU-only ONNX Runtime installed) |
| Auto-framing + smoothing | ✅ Done, checked on 4 clips; group framing (≥ 4 performers: zoom ≤ 1.9x, wider side margins) on by default, checked on 2 more ([results](docs/benchmarks.md#group-framing-default-since-2026-12-01)) |
| Face lighting restoration | 🟨 Implemented; evaluated on synthetic over-exposure only ([`docs/lighting_eval.md`](docs/lighting_eval.md): lowers face brightness error by 13–16% at gain 1.5–4 and dims blown-out highlights, but does not recover clipped detail); not yet shown on real stage footage |
| Split-screen debug view | ✅ Done |
| Unit tests | ✅ 196 passing, 2 skipped in a clean venv from `requirements.txt` (`pytest`, run 2026-12-04; no models or GPU needed; 193 passing, 4 skipped in the UGen300 venv, so the counts depend on installed packages). The 2 on-device tests skip without a UGen300; a few others skip depending on installed packages (`onnx`, `hailo_platform`) |
| UGen300 (Hailo) backend | ✅ Done: precompiled YOLOv8m-pose HEF, async inference, measured on 4 clips ([`docs/ugen300.md`](docs/ugen300.md)) |
| Optional YOLOX + RTMPose Hailo path | 🟨 Host-side code and tooling done (pre/post-processing checked against rtmlib and through ONNX emulation); HEFs not compiled, not run on the device ([`docs/hailo_port.md`](docs/hailo_port.md)) |
| Power measurement / full-power (3 A) numbers | 🟨 Whole-laptop battery power measured with [`scripts/measure_power.py`](scripts/measure_power.py): about 10x less energy per frame on the UGen300 than on the CPU (0.63 J vs 6.53 J), at similar total power (details in [benchmarks](docs/benchmarks.md#power-whole-laptop-battery-discharge)). Not the chip's own draw (`hailortcli measure-power` is not supported on the USB stick); full-power (3 A) numbers not done (all UGen300 numbers are at 1.5 A, reduced-performance mode) |
| Multi-performer focus selection | 🟨 Experimental, off by default: motion-based lead selection frames a duo among still side performers; a near-still soloist is not caught ([results](docs/benchmarks.md#stage-ii-experiment-lead-performer-selection-off-by-default)) |
| Live stream output (RTMP) | ⬜ Not done |
| Automatic highlight clips | ⬜ Not done |

## Performance

> All rows: same laptop (Intel Core i5-11320H, 8 GB RAM), 1080p 60 fps stage clips, output 1920×1080. The CPU row covers clips A–D plus demo2 (an earlier segment of clip A's show, measured in Stage I and kept as recorded; it sets the 260 ms upper end of the CPU latency range); the UGen300 rows cover clips A–D, with pose detection on the NPU (`--backend hailo`) and everything else on the CPU.

![Throughput: CPU vs UGen300](assets/figures/chart_fps_cpu_vs_npu.png)

![Latency: CPU vs UGen300](assets/figures/chart_latency_cpu_vs_npu.png)

| Platform | Input | Pipeline | FPS | End-to-end latency |
|---|---|---|---|---|
| Intel Core i5-11320H (CPU only) | 1080p, 60 fps clips | framing + lighting (full) | 4.6 – 5.8 | 144 – 260 ms median over all frames; ~300 ms on frames that run detection |
| + ASUS UGen300, async (default) | 1080p, 60 fps clips | framing + lighting (full) | **61.4 – 65.9** | **12 – 13 ms median, ≤ 17 ms p95** (+ ~33 ms pose age) |
| + ASUS UGen300, sync | 1080p, 60 fps clips | framing + lighting (full) | 33.6 – 34.9 | 26 – 31 ms median |
| Stage II target | 1080p | full pipeline | ≥ 30 | ≤ 100 ms |

Both Stage II targets are met, even in the synchronous mode. Notes on these numbers:

- **Lower bound.** The laptop's only USB-C port advertises 1.5 A, so HailoRT runs the UGen300 in reduced-performance mode. Numbers with a 3 A supply are still to come.
- **Pose age.** In async mode the pose used for a frame is one detect cycle older: 2 source frames, about 33 ms on 60 fps footage. Adding it to the latency still leaves async well under 100 ms.
- **Not included:** the UGen300 rows exclude video encoding (about 2.5 ms per frame in the CPU runs).
- **Group framing** (on by default since 2026-12-01) only changes the crop geometry; a UGen300 re-run gave 60.9–68.0 FPS and 12–13 ms median latency, within run-to-run variation of the numbers above.
- **Different pose models.** CPU uses YOLOX-m + RTMPose-m, the NPU uses YOLOv8m-pose. Framing quality (subject completeness, smoothness, zoom) is the same in async and sync mode.

Test conditions, per-clip numbers and the model comparison: [`docs/benchmarks.md`](docs/benchmarks.md). On the CPU, detection is about 95% of the per-frame time; this is the part the UGen300 takes over.

## Models

| Task | Model | Source | License |
|---|---|---|---|
| Person detection (CPU) | YOLOX-m (HumanArt weights), ONNX | [rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab MMPose | code: Apache-2.0 |
| Pose, 17 keypoints (CPU) | RTMPose-m (body7), ONNX | [rtmlib](https://github.com/Tau-J/rtmlib) / OpenMMLab MMPose | code: Apache-2.0 |
| Person detection + pose, 17 keypoints (UGen300) | YOLOv8m-pose (YOLOv8s-pose as faster option), precompiled `hailo10h` HEFs | [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) v5.5.0; weights by Ultralytics | weights: AGPL-3.0 |
| Face region | derived from pose keypoints (nose, eyes, ears), no separate model | — | — |
| Person segmentation | not used | — | — |

The CPU path keeps YOLOX + RTMPose (Apache-2.0 code). The default UGen300 path runs the precompiled Hailo Model Zoo `yolov8m_pose.hef` (`src/detection/hailo_backend.py`, fetched with `scripts/download_models.py --hailo` together with the optional `yolov8s_pose.hef`); the weights of both come from Ultralytics and are licensed AGPL-3.0. The optional two-stage Hailo path uses the same YOLOX + RTMPose models as the CPU path, to be compiled to HEF with the Hailo Dataflow Compiler; these HEFs are not compiled yet (`src/detection/hailo_two_stage.py`, `hailo.model_family: yolox_rtmpose`); see [`docs/hailo_port.md`](docs/hailo_port.md) for the cut points, calibration and compile steps.

The pretrained weights were trained on public datasets: check the weight and dataset terms before commercial deployment. Model weights are not stored in this repository; `scripts/download_models.py` fetches them.

### Licensing and commercial use

The StageLens code in this repository is Apache-2.0. The default UGen300 path uses YOLOv8m-pose (and optionally YOLOv8s-pose) weights from Ultralytics, which are licensed AGPL-3.0; Ultralytics also offers them under a separate [Enterprise license](https://www.ultralytics.com/license). AGPL-3.0 permits commercial use, but its conditions (including source-code obligations on distribution and, for modified versions, on use over a network, section 13) may reach beyond the weights depending on how a system is built, distributed or deployed. This is not legal advice; check the license terms for your own deployment.

To avoid the AGPL-3.0 weights, the options are an Ultralytics Enterprise license, or the optional YOLOX + RTMPose path (`hailo.model_family: yolox_rtmpose`), whose rtmlib / MMPose code and released weights are Apache-2.0; their training datasets (HumanArt, body7) have their own terms. These HEFs are not compiled yet and have not been run on the device; see [`docs/hailo_port.md`](docs/hailo_port.md).

All third-party components and their licenses: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Repository Structure

```
stagelens/
├── README.md
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── requirements.txt / pyproject.toml
├── configs/
│   └── default.yaml          # all tunable parameters (CLI flags override)
├── src/
│   ├── main.py               # CLI entry point
│   ├── pipeline.py           # per-frame pipeline shared by main.py and benchmark.py
│   ├── config.py             # YAML + CLI merge
│   ├── datatypes.py          # Person / FrameResult dataclasses
│   ├── capture/              # video file / camera source
│   ├── detection/            # pose backends: rtmlib (cpu/cuda), Hailo YOLOv8-pose (UGen300),
│   │                         #   optional two-stage Hailo YOLOX + RTMPose, ONNX emulator; IoU tracker
│   ├── framing/              # target crop, virtual camera, sub-pixel crop & upscale
│   ├── lighting/             # keypoint face masks + highlight restoration
│   ├── overlay/              # debug layers, split / debug views
│   ├── output/               # ffmpeg writer (H.264 + original audio)
│   └── utils/                # stage timer, quality metrics
├── scripts/
│   ├── download_models.py    # pre-fetch ONNX weights into models/ (--hailo: UGen300 HEFs)
│   ├── benchmark.py          # per-stage timings + quality metrics → CSV / JSON / Markdown
│   ├── director_cut.py       # director-assisted (offline) per-segment preset cut: detect / preview / render
│   ├── prepare_hailo_onnx.py # cut YOLOX for the Hailo DFC + build calibration sets
│   ├── hailo_compile.py      # ONNX → HEF (Hailo Dataflow Compiler, x86_64 Linux)
│   ├── inspect_hef.py        # HEF inputs/outputs + on-device smoke test
│   ├── check_hailo_parity.py # Hailo path vs CPU path: box recall, keypoint error
│   ├── eval_lighting.py      # SYNTHETIC over-exposure evaluation of lighting restoration
│   ├── measure_power.py      # whole-laptop battery power: idle / CPU / UGen300 benchmark
│   ├── record_demo.sh        # one-command UGen300 demo recording
│   └── mux_audio.sh          # re-attach the original audio track (fallback)
├── tests/                    # pytest, no models or GPU needed
├── docs/
│   ├── benchmarks.md         # measured numbers, test setup, what was and was not verified
│   ├── ugen300.md            # UGen300 backend: setup, async inference, results
│   ├── hailo_port.md         # optional YOLOX + RTMPose → HEF porting guide
│   ├── lighting_eval.md      # SYNTHETIC over-exposure evaluation of lighting restoration
│   ├── consent/              # footage license (CSIE Student Association) and performer consent record
│   └── presentation/         # final deck (StageLens.pdf); Stage I results slides (stage1_results.*)
├── assets/
│   ├── before_after.gif      # README visual
│   └── figures/              # before/after stills, Stage I charts, Stage II CPU-vs-NPU charts, architecture diagram,
│                             #   synthetic lighting-eval figure
├── demo/                     # demo video (not tracked by git, see demo/README.md)
├── samples/                  # input clips go here (not tracked, see samples/README.md)
├── models/                   # downloaded weights (not tracked): ONNX files,
│                             #   hailo10h/ (Model Zoo HEFs), hailo/ (optional self-compiled HEFs)
└── out/                      # run outputs and timing CSVs (not tracked)
```

## Roadmap

**Stage I (by 2026/10/14)** — PC prototype
- ✅ Auto-framing with smoothed virtual camera
- 🟨 Face lighting restoration (implemented; evaluated on synthetic over-exposure only — [`docs/lighting_eval.md`](docs/lighting_eval.md); not yet shown on real stage footage)
- ✅ Split-screen demo video, benchmarks and proposal slides

**Stage II (2026/11/6 – 12/4)** — UGen300 integration
- ✅ Run detection + pose on the UGen300 (precompiled YOLOv8m-pose HEF, async inference)
- ✅ Measure FPS and latency on the target hardware (61.4–65.9 FPS, 12–13 ms median, at 1.5 A)
- 🟨 Optional YOLOX + RTMPose HEF path (host-side code and tooling done, HEFs not compiled)
- ⬜ Re-measure power at full power (3 A USB-C supply); whole-laptop power at 1.5 A is done (`scripts/measure_power.py`), chip-only power is not measurable on the USB stick
- 🟨 Multi-performer focus selection: experimental motion-based lead selection, off by default (`--set framing.lead_enabled=true`, [results](docs/benchmarks.md#stage-ii-experiment-lead-performer-selection-off-by-default))
- ⬜ Live stream output (RTMP) and automatic highlight clips
- ⬜ Packaged "plug in and press start" box for schools and dance studios

## Responsible Use

- **Restoration, not alteration.** Lighting restoration only compensates for camera exposure limits. StageLens does not change faces, bodies or performances.
- **Consent.** Users of StageLens should follow the recording policies of their venue and obtain consent from performers (or guardians of minors). This repository does not include performance footage.
- **Local by default.** StageLens processes video on-device and does not upload footage anywhere.
- **About the demo footage.** The clips behind the published numbers and the demo video were cut from recordings of 資訊之夜 (CSIE Night) 2025 and 2026, **provided by the NTU CSIE Student Association (國立臺灣大學資訊工程學系系學會)**, which owns the recordings. The Student Association licensed the footage to the team for StageLens development and the competition entry ([license](docs/consent/NTU_CSIE_Student_Association_Video_License.pdf)), and the performers who appear in it gave separate likeness consent ([consent record](docs/consent/PERFORMER_CONSENT.md)). The footage itself is not included in this repository and is not licensed for reuse; if you reuse this project, use footage and music you have rights to.

## Team

| Name | Role |
|---|---|
| Chun-Yu Wang (王淳郁) | Problem definition and system architecture; hardware integration (camera, capture card, UGen300); detection and pose pipeline; Stage II model porting to Hailo |
| Hao-Yu Yen (顏浩宇) | Framing, lighting and output modules; benchmarking (FPS, latency, framing quality); demo video filming and editing |

Contact: b13902063@csie.ntu.edu.tw · b13902115@csie.ntu.edu.tw

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE). Third-party models are subject to their own licenses listed in [Models](#models). The default UGen300 path depends on AGPL-3.0 model weights (YOLOv8m-pose, YOLOv8s-pose); see [Licensing and commercial use](#licensing-and-commercial-use) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
