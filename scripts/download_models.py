"""預先下載 ONNX 權重到 models/（權重不入庫）。

    python scripts/download_models.py                       # configs/default.yaml 使用的模型
    python scripts/download_models.py --mode lightweight    # CPU 原型建議先用 lightweight 確認流程
    python scripts/download_models.py --model all --mode all
    python scripts/download_models.py --hailo               # UGen300 用的 Hailo-10H HEF（yolov8m/s pose）

網址取自已安裝的 rtmlib（YOLOX / RTMPose / RTMO，Apache-2.0），主站失敗時 rtmlib 會自動改用
Hugging Face 鏡像。下載後 src/detection/rtmlib_backend.py 會優先使用 models/ 中的檔案，可離線執行。

--hailo 會從 Hailo Model Zoo（v5.5.0，MIT；權重為 Ultralytics YOLOv8，AGPL-3.0）下載預先編譯好的
hailo10h HEF 到 models/hailo10h/，HailoRT 版本必須同為 5.5.0。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_CONFIG, POSE_MODELS, POSE_MODES, REPO_ROOT, load_config  # noqa: E402

HAILO_ZOO = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h"
HAILO_HEFS = ("yolov8m_pose", "yolov8s_pose")


def download_hefs(dst_dir: Path, force: bool) -> int:
    from urllib.request import urlretrieve

    dst_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name in HAILO_HEFS:
        dst = dst_dir / f"{name}.hef"
        if dst.exists() and not force:
            print(f"[skip] hailo/{name:<22} {dst.name} (already exists)")
            continue
        url = f"{HAILO_ZOO}/{name}.hef"
        print(f"[get ] hailo/{name:<22} {url}")
        try:
            urlretrieve(url, dst.with_suffix(".part"))
            dst.with_suffix(".part").replace(dst)
        except Exception as e:  # 網路錯誤時繼續下載其他模型
            print(f"[fail] {name}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"[ ok ] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return failed


def main() -> int:
    defaults = load_config([])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=(*POSE_MODELS, "all"), default=defaults.detection.model)
    ap.add_argument("--mode", choices=(*POSE_MODES, "all"), default=defaults.detection.mode)
    ap.add_argument("--dir", type=Path, default=defaults.models_dir, help="download directory (default: models/)")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    ap.add_argument("--hailo", action="store_true", help="download the Hailo-10H HEFs (UGen300) instead of ONNX")
    args = ap.parse_args()

    if args.hailo:
        return 1 if download_hefs(args.dir / "hailo10h", args.force) else 0

    from src.detection.rtmlib_backend import local_model_path, model_specs

    from rtmlib.tools.file import download_checkpoint

    models = POSE_MODELS if args.model == "all" else (args.model,)
    modes = POSE_MODES if args.mode == "all" else (args.mode,)
    urls: dict[str, str] = {}
    for model in models:
        for mode in modes:
            for role, (url, _) in model_specs(model, mode).items():
                urls.setdefault(url, f"{model}/{mode}/{role}")

    args.dir.mkdir(parents=True, exist_ok=True)
    print(f"defaults from {DEFAULT_CONFIG.relative_to(REPO_ROOT)}; saving to {args.dir}")
    failed = 0
    for url, label in urls.items():
        dst = local_model_path(url, args.dir)
        if dst.exists() and not args.force:
            print(f"[skip] {label:<28} {dst.name} (already exists)")
            continue
        if dst.exists():
            dst.unlink()
        print(f"[get ] {label:<28} {url}")
        try:
            path = Path(download_checkpoint(url, dst_dir=str(args.dir)))
        except Exception as e:  # 網路錯誤時繼續下載其他模型
            print(f"[fail] {label}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        if path.resolve() != dst.resolve():
            path.replace(dst)
        print(f"[ ok ] {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
