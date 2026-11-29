"""把偵測與姿態 ONNX 編譯成 UGen300（Hailo-10H）的 .hef。

⚠ 需在裝有 Hailo Dataflow Compiler（hailo_sdk_client）的 x86_64 Linux 執行（Apple Silicon Mac 不行，
  可用 Hailo 提供的 Docker 或 Linux 機器）。先在任何電腦跑 scripts/prepare_hailo_onnx.py 產生
  截斷版 ONNX 與校正資料，再把 models/hailo/ 整個資料夾帶過來。

    python scripts/hailo_compile.py --which det  --onnx models/hailo/<yolox>_hailo_cut.onnx
    python scripts/hailo_compile.py --which pose --onnx models/<rtmpose>.onnx

輸出：models/hailo/yolox_m_humanart.hef、models/hailo/rtmpose_m_body7.hef（與 configs/default.yaml 對應）。

重點（與 host 端後處理的約定，改了這裡就要改 hailo 設定）：
- det：吃 BGR uint8，letterbox 左上、補 114，不做正規化；截在 9 個 head conv，輸出為 logits（det_logits: true）。
- pose：吃 BGR uint8，正規化寫進 HEF（normalization layer），輸出 simcc_x / simcc_y。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
POSE_MEAN = [123.675, 116.28, 103.53]
POSE_STD = [58.395, 57.12, 57.375]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile StageLens ONNX models to Hailo HEF")
    ap.add_argument("--which", choices=("det", "pose"), required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib", help="calibration .npy (default: models/hailo/calib_<which>.npy)")
    ap.add_argument("--out", help="output .hef path")
    ap.add_argument("--hw-arch", default="hailo10h")
    ap.add_argument("--opt-level", type=int, default=2,
                    help="model_optimization_flavor optimization_level (0 = fastest compile, 2+ = better accuracy)")
    ap.add_argument("--calib-limit", type=int, default=1024)
    args = ap.parse_args()

    import numpy as np
    import onnx
    from hailo_sdk_client import ClientRunner

    hailo_dir = REPO / "models" / "hailo"
    calib_path = Path(args.calib or hailo_dir / f"calib_{args.which}.npy")
    out = Path(args.out or hailo_dir / ("yolox_m_humanart.hef" if args.which == "det" else "rtmpose_m_body7.hef"))
    name = "stagelens_" + args.which

    model = onnx.load(args.onnx)
    inp = model.graph.input[0]
    in_shape = [d.dim_value or 1 for d in inp.type.tensor_type.shape.dim]
    end_nodes = [n.name for n in model.graph.node if any(o in {g.name for g in model.graph.output} for o in n.output)]
    print(f"[compile] {name}: input {inp.name} {in_shape}, end nodes {end_nodes}")

    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(args.onnx, name, start_node_names=[inp.name], end_node_names=end_nodes,
                                net_input_shapes={inp.name: in_shape})
    runner.save_har(str(out.with_suffix(".parsed.har")))

    script = [f"model_optimization_flavor(optimization_level={args.opt_level}, compression_level=0)"]
    if args.which == "pose":
        script.insert(0, f"normalization1 = normalization({POSE_MEAN}, {POSE_STD})")
    runner.load_model_script("\n".join(script) + "\n")

    calib = np.load(calib_path)[: args.calib_limit]
    print(f"[compile] calibration set {calib_path}: {calib.shape} {calib.dtype}")
    runner.optimize(calib.astype(np.float32))
    runner.save_har(str(out.with_suffix(".quantized.har")))

    hef = runner.compile()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(hef)
    print(f"[compile] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
