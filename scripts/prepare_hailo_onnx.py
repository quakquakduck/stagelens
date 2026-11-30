"""產出 Hailo DFC 編譯需要的檔案（在任何電腦上都能跑，不需要 Hailo SDK）。

    python scripts/download_models.py
    python scripts/prepare_hailo_onnx.py --calib-video samples/demo.mp4 --calib-count 512

輸出到 models/hailo/：
  <yolox>_hailo_cut.onnx   YOLOX 截在 9 個 head conv，NMS 等後處理留給 host
  <rtmpose>.onnx 路徑      直接使用原檔（輸出 simcc_x / simcc_y）
  calib_det.npy            (N, H, W, 3) uint8，letterbox 後的偵測輸入，供 DFC optimize 量化校正
  calib_pose.npy           (M, 256, 192, 3) uint8，CPU 偵測框裁出的姿態輸入
  dfc_info.txt             end nodes、輸入尺寸等，抄進 scripts/hailo_compile.py 即可

校正資料一定要用真實舞台畫面（強光、遠距、多人），量化才會貼近實際使用情境。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.config import REPO_ROOT  # noqa: E402
from src.detection import hailo_postprocess as hp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", default="balanced", choices=("lightweight", "balanced", "performance"))
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "models" / "hailo"))
    ap.add_argument("--calib-video", action="append", default=[], help="stage footage for calibration (repeatable)")
    ap.add_argument("--calib-count", type=int, default=512, help="frames for the detector calibration set")
    args = ap.parse_args()

    import onnx

    from src.detection.onnx_emulator import cut_onnx, end_node_names, find_yolox_head_convs
    from src.detection.rtmlib_backend import local_model_path, model_specs

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = model_specs("rtmpose", args.mode)
    det_onnx = local_model_path(specs["det"][0], args.models_dir)
    pose_onnx = local_model_path(specs["pose"][0], args.models_dir)
    for p in (det_onnx, pose_onnx):
        if not p.exists():
            sys.exit(f"{p} not found: run scripts/download_models.py --mode {args.mode} first")

    det_model = onnx.load(str(det_onnx))
    heads = find_yolox_head_convs(det_model)
    if len(heads) != 9:
        sys.exit(f"expected 9 YOLOX head convs, found {len(heads)}: {heads}")
    cut = cut_onnx(det_onnx, out / f"{det_onnx.stem}_hailo_cut.onnx", heads)
    end_nodes = end_node_names(cut)

    det_in = det_model.graph.input[0]
    det_shape = [d.dim_value for d in det_in.type.tensor_type.shape.dim]
    pose_model = onnx.load(str(pose_onnx))
    pose_in = pose_model.graph.input[0]
    pose_shape = [d.dim_value for d in pose_in.type.tensor_type.shape.dim]
    pose_outs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in pose_model.graph.output]

    info = [
        f"detector ONNX:      {det_onnx}",
        f"detector cut ONNX:  {cut}",
        f"detector input:     {det_in.name} {det_shape} (BGR, 0-255, letterbox top-left, pad 114, no normalization)",
        f"detector end nodes: {end_nodes}",
        f"detector end tensors: {heads}",
        f"pose ONNX:          {pose_onnx}",
        f"pose input:         {pose_in.name} {pose_shape} (BGR crop; normalization mean={hp.POSE_MEAN} std={hp.POSE_STD})",
        f"pose outputs:       {pose_outs}",
    ]

    if args.calib_video:
        det_set, pose_set = build_calibration(args, det_shape, pose_shape)
        np.save(out / "calib_det.npy", det_set)
        np.save(out / "calib_pose.npy", pose_set)
        info += [f"calib_det.npy:      {det_set.shape} {det_set.dtype}",
                 f"calib_pose.npy:     {pose_set.shape} {pose_set.dtype}"]
    else:
        info.append("calibration sets:   not generated (pass --calib-video)")

    (out / "dfc_info.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    return 0


def build_calibration(args, det_shape, pose_shape) -> tuple[np.ndarray, np.ndarray]:
    """從影片均勻抽幀：偵測輸入用 letterbox；姿態輸入用 CPU 偵測框裁切（與實際推論相同流程）。"""
    import cv2

    from src.detection.rtmlib_backend import RtmlibBackend

    det_hw = (det_shape[2], det_shape[3])
    pose_wh = (pose_shape[3], pose_shape[2])
    cpu = RtmlibBackend("cpu", args.mode, "rtmpose", args.models_dir)

    frames = []
    per_video = max(1, args.calib_count // len(args.calib_video))
    for path in args.calib_video:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or per_video
        for idx in np.linspace(0, total - 1, per_video).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
        cap.release()
    if not frames:
        sys.exit("no frames could be read from --calib-video")

    det_set, pose_set = [], []
    for i, frame in enumerate(frames):
        det_set.append(hp.letterbox(frame, det_hw)[0])
        if len(pose_set) < 4 * args.calib_count:
            for b in cpu.det(frame):
                pose_set.append(hp.pose_crop(frame, b, pose_wh).image)
        print(f"\r[calib] {i + 1}/{len(frames)} frames, {len(pose_set)} person crops", end="", file=sys.stderr)
    print(file=sys.stderr)
    if not pose_set:
        sys.exit("no persons detected in the calibration footage")
    rng = np.random.default_rng(0)
    pose_set = [pose_set[i] for i in rng.permutation(len(pose_set))[:args.calib_count * 2]]
    return np.stack(det_set), np.stack(pose_set)


if __name__ == "__main__":
    sys.exit(main())
