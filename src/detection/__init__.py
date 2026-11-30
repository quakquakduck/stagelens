from .base import PoseBackend, ScaledBackend, persons_from_arrays
from .tracker import Tracker


def make_backend(cfg) -> PoseBackend:
    """依 cfg.backend 建立姿態後端；cfg.infer_long_side > 0 時外包一層降解析度。"""
    if cfg.backend in ("cpu", "cuda"):
        from .rtmlib_backend import RtmlibBackend

        backend = RtmlibBackend(device=cfg.backend, mode=cfg.detection.mode,
                                model=cfg.detection.model, models_dir=cfg.models_dir)
    elif cfg.backend == "hailo":
        if cfg.hailo.model_family == "yolox_rtmpose":
            from .hailo_two_stage import HailoTwoStageBackend

            backend = HailoTwoStageBackend(cfg.hailo)
        else:
            from .hailo_backend import HailoBackend

            backend = HailoBackend(cfg.hef_path, score_thr=cfg.hailo.score_thr,
                                   nms_iou=cfg.hailo.nms_iou, max_det=cfg.hailo.max_det,
                                   async_infer=cfg.hailo.async_infer)
            return backend                 # HEF 輸入固定 640×640，letterbox 已經縮圖，不再包 ScaledBackend
    else:
        raise ValueError(f"unknown backend: {cfg.backend}")
    if cfg.infer_long_side and cfg.infer_long_side > 0:
        backend = ScaledBackend(backend, cfg.infer_long_side)
    return backend


__all__ = ["PoseBackend", "ScaledBackend", "Tracker", "make_backend", "persons_from_arrays"]
