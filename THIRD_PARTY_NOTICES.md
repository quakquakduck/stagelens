# Third-Party Notices

StageLens source code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). It uses the third-party components below, each under its own license. Model weights are not stored in this repository; `scripts/download_models.py` downloads them from the upstream sources.

## Models and runtime

| Component | Used for | Upstream | License |
|---|---|---|---|
| YOLOv8m-pose and YOLOv8s-pose weights (Ultralytics), precompiled `hailo10h` HEFs from Hailo Model Zoo v5.5.0 | Person detection + pose on the UGen300 (default Hailo path) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), [hailo-ai/hailo_model_zoo](https://github.com/hailo-ai/hailo_model_zoo) | Weights: AGPL-3.0 ([commercial license](https://www.ultralytics.com/license) available from Ultralytics). Model Zoo repository: MIT |
| YOLOX-m (HumanArt weights), ONNX | Person detection on the CPU and in the optional two-stage Hailo path | [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib), [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose), [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Code and released weights: Apache-2.0; training dataset (HumanArt) has its own terms |
| RTMPose-m (body7), ONNX | 17-keypoint pose on the CPU and in the optional two-stage Hailo path | [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib), [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose) | Code and released weights: Apache-2.0; training datasets (body7) have their own terms |
| hailo-apps pose example | Reference for the pose decoding in `src/detection/hailo_backend.py` (the decoding logic was adapted and vectorized; credited in the file header) | [hailo-ai/hailo-apps](https://github.com/hailo-ai/hailo-apps) | MIT |
| HailoRT 5.5.0 (libhailort, pyhailort, hailortcli) | UGen300 runtime; installed separately, not bundled | [hailo-ai/hailort](https://github.com/hailo-ai/hailort) | MIT (the `hailonet` GStreamer plugin, not used by StageLens, is LGPL-2.1-or-later) |
| HailoRT USB driver (`hailort-usb-driver`) and Hailo-10H firmware | Device driver and firmware for the UGen300; installed separately from the Hailo Developer Zone, not bundled | [Hailo Developer Zone](https://hailo.ai/developer-zone/) | Under the license terms of the Hailo packages |

The pretrained weights were trained on public datasets that have their own terms; check them before commercial deployment. See [README › Licensing and commercial use](README.md#licensing-and-commercial-use).

## Python dependencies

Licenses as reported by `pip show` for the versions installed in our test environment (`requirements.txt`):

| Package | Used for | Upstream | License |
|---|---|---|---|
| numpy | Array math | [numpy.org](https://numpy.org) | BSD-3-Clause (with bundled MIT, Zlib, 0BSD, CC0-1.0 parts) |
| opencv-python | Video I/O, image processing | [opencv/opencv-python](https://github.com/opencv/opencv-python) | Apache-2.0 (the wheel bundles third-party libraries such as FFmpeg under their own licenses; see the wheel's `LICENSE-3RD-PARTY.txt`) |
| onnx | Hailo porting tools only (`prepare_hailo_onnx.py`, `check_hailo_parity.py`) | [onnx/onnx](https://github.com/onnx/onnx) | Apache-2.0 |
| onnxruntime | CPU inference | [onnxruntime.ai](https://onnxruntime.ai) | MIT |
| rtmlib | YOLOX / RTMPose wrappers and weight download | [Tau-J/rtmlib](https://github.com/Tau-J/rtmlib) | Apache-2.0 |
| PyYAML | Config files | [pyyaml.org](https://pyyaml.org) | MIT |
| tqdm | Progress bars | [tqdm.github.io](https://tqdm.github.io) | MPL-2.0 AND MIT |
| imageio-ffmpeg | Fallback ffmpeg binary for audio muxing | [imageio/imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | BSD-2-Clause (the bundled ffmpeg binary has its own license) |
| pytest | Tests only | [docs.pytest.org](https://docs.pytest.org) | MIT |
