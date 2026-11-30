"""列出 HEF 的輸入輸出（名稱、形狀、格式），並用假資料跑一次 HailoBackend 檢查形狀是否對得上。

在接著 UGen300 的電腦上執行：
    python scripts/inspect_hef.py models/hailo/yolox_m_humanart.hef models/hailo/rtmpose_m_body7.hef
    python scripts/inspect_hef.py --smoke-test        # 用 configs/default.yaml 的 hailo 設定跑一幀
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def describe(path: str) -> None:
    from hailo_platform import HEF

    hef = HEF(path)
    print(f"== {path}")
    for kind, infos in (("input", hef.get_input_vstream_infos()), ("output", hef.get_output_vstream_infos())):
        for i in infos:
            print(f"  {kind:6s} {i.name:50s} shape={tuple(i.shape)} format={i.format.type} order={i.format.order}")


def smoke_test() -> None:
    import numpy as np

    from src.config import load_config
    from src.detection.hailo_two_stage import HailoTwoStageBackend as HailoBackend, describe_outputs

    cfg = load_config(["--backend", "hailo"])
    backend = HailoBackend(cfg.hailo)
    print(f"[smoke] {backend.name}")
    frame = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    det_out = backend.det.run([np.zeros(backend.det.input_shape, np.uint8)])[0]
    print(f"[smoke] det outputs: {describe_outputs(det_out)}")
    for _ in range(3):
        t0 = time.perf_counter()
        persons = backend.infer(frame)
        print(f"[smoke] infer: {len(persons)} persons, {(time.perf_counter() - t0) * 1000:.1f} ms, "
              f"timings {({k: round(v, 2) for k, v in backend.last_timings.items()})}")
    backend.estimate(frame, np.array([[800, 200, 1100, 900]], np.float32))
    print(f"[smoke] pose ok: {({k: round(v, 2) for k, v in backend.last_timings.items()})}")
    backend.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("hefs", nargs="*")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    for p in args.hefs:
        describe(p)
    if args.smoke_test:
        smoke_test()
    if not args.hefs and not args.smoke_test:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
