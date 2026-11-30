# Porting StageLens to the ASUS UGen300 (Hailo-10H)

> This guide covers the optional two-stage path (YOLOX + RTMPose compiled to HEF by us), selected with `hailo.model_family: yolox_rtmpose`. The default Hailo path runs the precompiled Model Zoo `yolov8m_pose.hef` and needs no compilation; see [`ugen300.md`](ugen300.md).

The UGen300 runs only the neural networks. Pre- and post-processing stay on the host CPU, so the
framing, lighting and output stages are unchanged.

```
frame ─► letterbox (CPU) ─► [UGen300] YOLOX backbone + 9 head convs ─► decode + NMS (CPU) ─► person boxes
      ─► affine crop per person (CPU) ─► [UGen300] RTMPose ─► SimCC argmax (CPU) ─► 17 keypoints
```

| File | Role |
|---|---|
| `src/detection/hailo_postprocess.py` | Host-side pre/post-processing in NumPy. Each function mirrors rtmlib, and `tests/test_hailo_postprocess.py` checks them against rtmlib directly. |
| `src/detection/hailo_two_stage.py` | `HailoTwoStageBackend` plus `HailoRTRunner`, which uses the HailoRT InferModel API with FLOAT32 outputs. Selected with `hailo.model_family: yolox_rtmpose`. |
| `src/detection/onnx_emulator.py` | Emulates the UGen300 with ONNX Runtime, so the whole path can be tested without the device. |
| `scripts/prepare_hailo_onnx.py` | Cuts YOLOX at its head convs and builds calibration sets from stage footage. Runs on any computer. |
| `scripts/hailo_compile.py` | Compiles ONNX to HEF with the Hailo Dataflow Compiler. Needs an x86_64 Linux machine with the DFC installed. |
| `scripts/inspect_hef.py` | Prints HEF inputs and outputs and runs a smoke test on the device. |
| `scripts/check_hailo_parity.py` | Compares the Hailo path with the CPU path (box recall and keypoint error). |

## Workflow

```bash
# 1. Any computer (no Hailo SDK needed)
python scripts/download_models.py
python scripts/prepare_hailo_onnx.py --calib-video <stage footage>.mp4 --calib-count 512
python scripts/check_hailo_parity.py --input <clip>.mp4          # emulate mode: expect ~0 px error

# 2. x86_64 Linux with the Hailo Dataflow Compiler (copy models/hailo/ over)
python scripts/hailo_compile.py --which det  --onnx models/hailo/<yolox>_hailo_cut.onnx
python scripts/hailo_compile.py --which pose --onnx models/<rtmpose>.onnx

# 3. Host with the UGen300 + HailoRT (copy the two .hef files to models/hailo/)
python scripts/inspect_hef.py models/hailo/*.hef --smoke-test
python scripts/check_hailo_parity.py --input <clip>.mp4 --hailo-mode device   # quantization loss
python scripts/benchmark.py --input <clip>.mp4 --backend hailo --set hailo.model_family=yolox_rtmpose  # FPS / latency
```

## Agreements between the HEF and the host code

If you change any of these when compiling, change the matching `hailo:` setting in `configs/default.yaml`.

| Item | Detector (YOLOX) | Pose (RTMPose) |
|---|---|---|
| Input | BGR uint8, letterbox at the **top-left**, padded with 114 | BGR uint8 affine crop, 192×256 |
| Normalization | none | **inside the HEF** (`normalization1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])`) |
| Cut point | 9 head convs (reg / obj / cls × strides 8, 16, 32) | full model |
| Output | 9 NHWC tensors, **logits** (`det_logits: true`) | `simcc_x` (17×384), `simcc_y` (17×512) |
| Host post-processing | sigmoid, grid decode, NMS (`det_score_thr`, `det_nms_iou`) | argmax and rescale |

The host identifies the 9 YOLOX outputs by shape, not by name: spatial size gives the stride and 4 channels marks reg.
The SimCC outputs are told apart by length. Renamed outputs after recompiling therefore do not break anything.

## Using a Hailo Model Zoo detector instead

If compiling YOLOX is slow, a Hailo Model Zoo person or COCO detector that has NMS inside the HEF also works:

```yaml
hailo:
  det_hef: models/hailo/<model_zoo_detector>.hef
  det_format: hailo_nms      # or auto, which detects the NMS output format
  det_rgb: true              # most Model Zoo models expect RGB
  det_pad_center: true       # most Model Zoo models letterbox centered
  person_class_id: 0         # COCO "person"
```

Check the model's own preprocessing in the Model Zoo docs. If it differs, the boxes come out shifted or scaled, and `check_hailo_parity.py --hailo-mode device` shows a low recall.

## Thresholds

The YOLOX ONNX used in Stage I may run NMS inside the model, and rtmlib then keeps boxes with a score above 0.3.
On Hailo, the NMS runs on the host with `det_score_thr: 0.3` and `det_nms_iou: 0.5`. If the parity check in emulate mode shows a different person count, tune these two values until recall is about 100%.
