"""比對 Hailo 路徑與 CPU（rtmlib）路徑的偵測 / 關鍵點是否一致。

兩種模式：
  emulate（預設，不需要 UGen300）：用 ONNX Runtime 模擬 HEF 的輸入輸出，驗證 host 端前後處理。
      python scripts/check_hailo_parity.py --input samples/demo.mp4 --max-frames 200
  device（在接著 UGen300 的電腦上）：用真的 HEF，量化誤差也會反映在結果裡。
      python scripts/check_hailo_parity.py --input samples/demo.mp4 --hailo-mode device

emulate 的誤差應接近 0（只差浮點運算順序）；device 的誤差就是量化損失，數字可直接放進
docs/benchmarks.md 的「Quantization parity」。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.capture import VideoSource  # noqa: E402
from src.config import build_parser, config_from_args  # noqa: E402
from src.datatypes import KPT_THR  # noqa: E402
from src.detection.base import ScaledBackend  # noqa: E402


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(ref, test, thr=0.5):
    """依 bbox IoU 貪婪配對兩組 Person。"""
    pairs, used = [], set()
    for i, r in enumerate(ref):
        best, bj = thr, None
        for j, t in enumerate(test):
            if j not in used and (v := iou(r.bbox, t.bbox)) >= best:
                best, bj = v, j
        if bj is not None:
            used.add(bj)
            pairs.append((r, test[bj]))
    return pairs


def main() -> int:
    ap = build_parser("Compare the Hailo backend against the CPU backend")
    ap.add_argument("--hailo-mode", choices=("emulate", "device"), default="emulate")
    ap.add_argument("--every", type=int, default=5, help="use every N-th frame")
    ap.add_argument("--cut-dir", default="models/hailo", help="where the cut YOLOX ONNX is written (emulate)")
    args = ap.parse_args()
    cfg = config_from_args(args)
    if cfg.input is None:
        ap.error("--input is required")
    if cfg.detection.model != "rtmpose":
        ap.error("parity check supports the two-stage rtmpose model only")
    max_frames = cfg.max_frames or 200

    from src.detection.rtmlib_backend import RtmlibBackend, local_model_path, model_specs

    cpu = RtmlibBackend("cpu", cfg.detection.mode, "rtmpose", cfg.models_dir)
    if args.hailo_mode == "emulate":
        from src.detection.onnx_emulator import emulated_backend

        specs = model_specs("rtmpose", cfg.detection.mode)
        det_onnx = local_model_path(specs["det"][0], cfg.models_dir)
        pose_onnx = local_model_path(specs["pose"][0], cfg.models_dir)
        for p in (det_onnx, pose_onnx):
            if not p.exists():
                ap.error(f"{p} not found: run scripts/download_models.py first")
        hailo, heads = emulated_backend(det_onnx, pose_onnx, args.cut_dir, cfg.hailo)
        print(f"[parity] YOLOX cut at {len(heads)} head convs (DFC end nodes):\n  " + "\n  ".join(heads))
    else:
        from src.detection.hailo_two_stage import HailoTwoStageBackend as HailoBackend

        hailo = HailoBackend(cfg.hailo)
    print(f"[parity] reference: {cpu.name}\n[parity] test:      {hailo.name}")

    if cfg.infer_long_side and cfg.infer_long_side > 0:
        cpu, hailo = ScaledBackend(cpu, cfg.infer_long_side), ScaledBackend(hailo, cfg.infer_long_side)

    n_ref = n_test = n_matched = frames = 0
    errs, rel_errs, t_ref, t_test = [], [], [], []
    for idx, frame in VideoSource(cfg.input):
        if idx >= max_frames:
            break
        if idx % args.every:
            continue
        t0 = time.perf_counter()
        ref = cpu.infer(frame)
        t1 = time.perf_counter()
        test = hailo.infer(frame)
        t2 = time.perf_counter()
        t_ref.append((t1 - t0) * 1000)
        t_test.append((t2 - t1) * 1000)
        frames += 1
        n_ref += len(ref)
        n_test += len(test)
        for r, t in match(ref, test):
            n_matched += 1
            vis = (r.scores >= KPT_THR) & (t.scores >= KPT_THR)
            d = np.linalg.norm(r.keypoints[vis] - t.keypoints[vis], axis=1)
            errs.extend(d.tolist())
            h = max(r.bbox[3] - r.bbox[1], 1.0)
            rel_errs.extend((d / h).tolist())

    hailo.close()
    if not frames:
        print("[parity] no frames read")
        return 1
    def stat(a, fmt):
        return " / ".join(fmt.format(v) for v in (np.median(a), np.percentile(a, 95))) if a else "n/a (no matched persons)"
    recall = f"{n_matched / n_ref:.1%}" if n_ref else "n/a"
    print()
    print("| Item | Value |\n|---|---|")
    print(f"| Mode | {args.hailo_mode} |")
    print(f"| Frames compared | {frames} (every {args.every}th of first {max_frames}) |")
    print(f"| Persons CPU / Hailo / matched | {n_ref} / {n_test} / {n_matched} (recall {recall}) |")
    print(f"| Keypoint error, median / p95 | {stat(errs, '{:.2f} px')} |")
    print(f"| Keypoint error / person height, median / p95 | {stat(rel_errs, '{:.2%}')} |")
    print(f"| Inference time CPU / Hailo path, median | {np.median(t_ref):.1f} / {np.median(t_test):.1f} ms |")
    if args.hailo_mode == "emulate":
        print("\n(emulate: the Hailo path ran on ONNX Runtime, so its time is not an NPU number.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
