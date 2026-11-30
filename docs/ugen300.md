# Running StageLens on the ASUS UGen300 (Hailo-10H)

This page covers the Stage II backend: how the pose model runs on the UGen300 NPU, how to set it up, and what it measures.

## What runs where

```
 camera / video ──► letterbox 640×640, BGR→RGB (CPU, ~1.7 ms)
                          │
                          ▼
            ┌──────────────────────────────┐
            │ ASUS UGen300 · Hailo-10H NPU │   yolov8m_pose.hef
            │ backbone + heads (INT8)      │   9 raw output tensors (UINT8 / UINT16)
            └──────────────────────────────┘
                          │  USB
                          ▼
   score filter → dequantize kept rows → DFL box decode → NMS (CPU, ~1 ms)
                          │
                          ▼
   persons_from_arrays (N,17,2)+(N,17)  ──►  tracker → framing → lighting → output
```

- The NPU runs the whole network. The CPU only does letterboxing, dequantization of the few anchors above the score threshold, box decoding and NMS.
- The backend returns the same `Person` objects as the CPU backend (`persons_from_arrays`), so tracking, framing, lighting and output are unchanged.
- Inference is asynchronous by default: each detect call submits the current frame and returns the previous detect frame's result, so the ~32 ms NPU round trip overlaps with cropping, lighting and output of the frames in between. Two input/output buffer sets alternate. The pose used for a frame is one detect cycle older (about 33 ms at 60 fps with `detect_every: 2`); set `hailo.async_infer: false` for synchronous calls.
- Outputs are kept in the HEF's native UINT8/UINT16 format. Letting HailoRT convert all outputs to FLOAT32 on the host cost about 12 ms more per frame, so the backend dequantizes only the rows it keeps.

Code: [`src/detection/hailo_backend.py`](../src/detection/hailo_backend.py). The decoding follows Hailo's MIT-licensed [hailo-apps](https://github.com/hailo-ai/hailo-apps) pose example, rewritten to be vectorized with precomputed grids.

## Model

| | Stage I (CPU) | Stage II (UGen300) |
|---|---|---|
| Model | YOLOX-m + RTMPose-m (two-stage) | YOLOv8m-pose (single-stage), YOLOv8s-pose as faster option |
| Format | ONNX, onnxruntime | HEF compiled for Hailo-10H, HailoRT 5.5.0 |
| Source | rtmlib / OpenMMLab | Hailo Model Zoo v5.5.0, precompiled `hailo10h` HEF |
| Input | long side 960 | 640×640 letterbox |
| Keypoints | COCO-17 | COCO-17 (same layout) |

We use the precompiled Model Zoo HEF instead of compiling YOLOX + RTMPose ourselves: the Dataflow Compiler needs far more RAM than our 8 GB development laptop and a calibration set, and a single-stage pose model keeps the NPU path to one network call per frame. Hailo reports AP 62.3 (hardware, COCO) for `yolov8m_pose` on Hailo-10H.

On sample frames from clip A the median keypoint distance between the two backends is 4–9 px at 1080p for matched dancers.

**License note:** the YOLOv8 pose weights come from Ultralytics and are AGPL-3.0. They are not stored in this repository; `scripts/download_models.py --hailo` downloads them. See [Licensing and commercial use](../README.md#licensing-and-commercial-use) and [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Setup

Tested on Ubuntu 26.04 (x86_64), UGen300 over USB-C.

1. Install HailoRT 5.5.0 from the Hailo Developer Zone: `hailort_5.5.0_amd64.deb` and `hailort-usb-driver_5.5.0_amd64.deb`. Driver, firmware and Python wheel versions must all match. Do not install the ASUS UGen Utility (package 2.4.0-9): it bundles HailoRT 5.3.0 and would downgrade them.
2. Update the stick's firmware to the installed driver version: `sudo hailo_usb_loader fw-update`. Check with `hailortcli scan` and `hailortcli fw-control identify` (should report `HAILO10H`, firmware 5.5.0).
3. Python 3.12 environment (the HailoRT wheel is `cp312`):
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install hailort-5.5.0-cp312-cp312-linux_x86_64.whl
   .venv/bin/pip install -r requirements.txt
   ```
4. Download the HEFs: `python scripts/download_models.py --hailo` (saves `models/hailo10h/yolov8m_pose.hef` and `yolov8s_pose.hef`).

## Run

```bash
python src/main.py --backend hailo --input samples/clip_A_1m54.mp4 --view split
# faster, slightly less accurate model
python src/main.py --backend hailo --set hailo.hef=models/hailo10h/yolov8s_pose.hef --input 0
# benchmark (same clips and settings as Stage I)
python scripts/benchmark.py --backend hailo --input samples/clip_A_1m54.mp4
```

Options live under `hailo:` in [`configs/default.yaml`](../configs/default.yaml) (`hef`, `score_thr`, `nms_iou`, `max_det`, `async_infer`). `infer_long_side` does not apply: the HEF input is fixed at 640×640.

## Recording the demo

`scripts/record_demo.sh` produces demo footage of StageLens running on the UGen300 in one command:

```bash
scripts/record_demo.sh                                   # clip A, split view → out/demo_ugen300_clip_A_1m54_split.mp4
scripts/record_demo.sh --live                            # same, and also show the preview window for a screen recorder
scripts/record_demo.sh samples/clip_B_4m06.mp4 debug     # another clip / view (split | debug | output)
scripts/record_demo.sh samples/clip_A_1m54.mp4 split -- --max-frames 600   # extra args go to src/main.py
```

The script first runs `hailortcli fw-control identify` and prints the device lines (`Executing on device: usb/…`, `Firmware Version: 5.5.0`, `Device Architecture: HAILO10H`, plus the 1.5 A power warning if it applies). It then runs `src/main.py --backend hailo --view <view> --debug --output out/demo_ugen300_<clip>_<view>.mp4` (original audio kept). Python defaults to `~/ugen/venv/bin/python`; override with `PYTHON=...`.

What appears on screen in the split view: the raw stage on the left with skeletons, track IDs, the target box (yellow, dashed) and the crop window (green); the directed StageLens output on the right; and a HUD below the raw panel:

```
Backend: ASUS UGen300 (Hailo-10H NPU) | yolov8m_pose, async
FPS 47.9   latency 16 ms
detect 4.2  framing 0.4  lighting 3.9  render 2.8  compose 6.7  write 2.4 ms
zoom 2.27x   persons 5
```

The backend line only appears with `--debug` (or `--view debug`); the default `output` view is unchanged. With split view and MP4 encoding, clip A runs at about 45–48 FPS (600 frames, 1.5 A port); the higher numbers in [Results](#results) come from `scripts/benchmark.py` (output view, no debug overlay, no video encoding).

Suggested shots for the video:

1. The terminal running `scripts/record_demo.sh`, with `hailortcli` detecting the device (`HAILO10H`, firmware 5.5.0).
2. The physical UGen300 plugged into the laptop's USB-C port.
3. The split view running live (`--live`), raw stage vs. directed output.
4. A close-up of the HUD: the UGen300 backend line, FPS and latency.

## Power

The UGen300 needs a USB-C port that advertises 3.0 A for full performance. Our development laptop's only USB-C port advertises 1.5 A, so HailoRT runs the module in reduced-performance mode and prints a warning. **All numbers below were measured in that mode** and are a lower bound. A powered USB-C hub whose downstream port supplies 5 V / 3 A removes the limit; `hailortcli fw-control identify` no longer prints the warning when it works.

## Results

See [`benchmarks.md`](benchmarks.md#stage-ii-asus-ugen300) for the full tables. Summary:

| Backend | Model | FPS (framing + lighting) | Latency median / P95 | Detection per call |
|---|---|---:|---:|---:|
| CPU (i5-11320H) | YOLOX-m + RTMPose-m | 4.6–5.8 | 144–260 / 428–680 ms | ~298 ms |
| UGen300, 1.5 A, async (default) | YOLOv8m-pose | **61.4–65.9** (clips A–D) | 12–13 / 16–17 ms (+ ~33 ms pose age) | 32 ms on NPU, overlapped |
| UGen300, 1.5 A, sync | YOLOv8m-pose | 33.6–34.9 (clips A–D) | 26–31 / 43–44 ms | 32 ms |

Raw NPU numbers from `hailortcli run2` (1.5 A): `yolov8m_pose` 58.9 FPS, 16.5 ms hardware latency; `yolov8s_pose` 126.7 FPS, 7.8 ms.

## Next steps

- Re-measure with a 3 A USB-C supply.
