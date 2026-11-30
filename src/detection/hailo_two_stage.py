"""Stage II：ASUS UGen300（Hailo-10H）兩階段後端（YOLOX 偵測 + RTMPose 姿態，各一個自行編譯的 HEF）。

以 `hailo.model_family: yolox_rtmpose` 選用；預設的 yolov8-pose 單階段後端在 hailo_backend.py。

分工：NPU 只跑偵測與姿態模型的主幹；前後處理（letterbox、YOLOX decode + NMS、仿射裁切、
SimCC 解碼）在 host CPU 以 numpy 完成（hailo_postprocess.py）。輸出經 persons_from_arrays
轉成 Person，與 rtmlib 後端格式完全一致，framing / lighting / overlay / output 不需修改。

模型怎麼編譯成 .hef、該在哪裡截斷、正規化怎麼放進 HEF：見 docs/hailo_port.md。

推論引擎以 Runner 介面隔開：
- HailoRTRunner：真的 UGen300（需要 hailo_platform / HailoRT）。
- 測試與 scripts/check_hailo_parity.py 可塞入假的 runner 或 ONNX 模擬，沒有硬體也能驗證整條流程。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np

from ..datatypes import Person
from . import hailo_postprocess as hp
from .base import PoseBackend, persons_from_arrays


class Runner(Protocol):
    """一個已載入的模型。輸入、輸出都不含 batch 維度，影像為 NHWC。"""

    @property
    def input_shape(self) -> tuple[int, int, int]: ...          # (H, W, C)

    @property
    def is_nms(self) -> bool: ...                                # 輸出是否為 Hailo NMS 格式

    def run(self, inputs: Sequence[np.ndarray]) -> list[dict[str, object]]: ...

    def close(self) -> None: ...


class HailoTwoStageBackend(PoseBackend):
    def __init__(self, cfg=None, *, det_runner: Runner | None = None, pose_runner: Runner | None = None,
                 vdevice=None):
        """cfg 為 config.HailoConfig；det_runner / pose_runner 給測試或模擬用，省略時從 HEF 載入。"""
        from ..config import HailoConfig

        self.cfg = cfg or HailoConfig()
        self._owned_vdevice = None
        if det_runner is None or pose_runner is None:
            if vdevice is None:
                vdevice = self._owned_vdevice = make_vdevice()
            det_runner = det_runner or HailoRTRunner(vdevice, _resolve(self.cfg.det_hef), name="det")
            pose_runner = pose_runner or HailoRTRunner(vdevice, _resolve(self.cfg.pose_hef), name="pose")
        self.det = det_runner
        self.pose = pose_runner

        self.det_hw = tuple(self.det.input_shape[:2])
        ph, pw = self.pose.input_shape[:2]
        self.pose_wh = (pw, ph)
        fmt = self.cfg.det_format
        if fmt == "auto":
            fmt = "hailo_nms" if self.det.is_nms else "yolox"
        if fmt not in ("yolox", "hailo_nms"):
            raise ValueError(f"hailo.det_format must be auto | yolox | hailo_nms, got {fmt!r}")
        self.det_format = fmt
        self.name = f"hailo ({fmt}, det {self.det_hw[1]}x{self.det_hw[0]}, pose {pw}x{ph})"
        self.last_timings: dict[str, float] = {}

    # ------------------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """回傳原圖座標的人物框 (M,4) 與分數 (M,)。"""
        c = self.cfg
        t0 = time.perf_counter()
        img = frame_bgr[..., ::-1] if c.det_rgb else frame_bgr
        inp, lb = hp.letterbox(np.ascontiguousarray(img), self.det_hw, center=c.det_pad_center)
        t1 = time.perf_counter()
        out = self.det.run([inp])[0]
        t2 = time.perf_counter()
        if self.det_format == "hailo_nms":
            buf = out[next(iter(out))] if len(out) == 1 else out
            boxes, scores = hp.decode_hailo_nms(buf, self.det_hw, lb, class_id=c.person_class_id,
                                                score_thr=c.det_score_thr, max_det=c.max_persons)
        else:
            boxes, scores = hp.decode_yolox(out, self.det_hw, lb, class_id=c.person_class_id,
                                            score_thr=c.det_score_thr, iou_thr=c.det_nms_iou,
                                            logits=c.det_logits, max_det=c.max_persons)
        t3 = time.perf_counter()
        self.last_timings.update(det_pre=_ms(t0, t1), det_npu=_ms(t1, t2), det_post=_ms(t2, t3))
        return boxes, scores

    def estimate(self, frame_bgr: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """每個框跑一次 RTMPose；一次送整批進 NPU。回傳 (N,17,2)、(N,17)。"""
        t0 = time.perf_counter()
        crops = [hp.pose_crop(frame_bgr, b, self.pose_wh, normalize=self.cfg.pose_normalize_on_host)
                 for b in boxes]
        t1 = time.perf_counter()
        outs = self.pose.run([c.image for c in crops])
        t2 = time.perf_counter()
        kpts, scores = [], []
        for crop, out in zip(crops, outs):
            sx, sy = hp.split_simcc(out, self.pose_wh)
            k, s = hp.decode_simcc(sx, sy, crop, self.pose_wh)
            kpts.append(k)
            scores.append(s)
        t3 = time.perf_counter()
        self.last_timings.update(pose_pre=_ms(t0, t1), pose_npu=_ms(t1, t2), pose_post=_ms(t2, t3))
        return np.stack(kpts), np.stack(scores)

    def infer(self, frame_bgr: np.ndarray) -> list[Person]:
        self.last_timings = {}
        boxes, _ = self.detect(frame_bgr)
        if len(boxes) == 0:
            return []
        kpts, scores = self.estimate(frame_bgr, boxes)
        return persons_from_arrays(kpts, scores)

    def close(self) -> None:
        for r in (self.det, self.pose):
            r.close()
        if self._owned_vdevice is not None:
            _release(self._owned_vdevice)
            self._owned_vdevice = None


# ----------------------------------------------------------------------
# HailoRT（hailo_platform）實作
# ----------------------------------------------------------------------

def make_vdevice():
    """建立一個 VDevice，啟用 scheduler，讓偵測與姿態兩個 HEF 共用同一顆 NPU。"""
    try:
        from hailo_platform import HailoSchedulingAlgorithm, VDevice
    except ImportError as e:
        raise RuntimeError(
            "hailo_platform is not installed. Install HailoRT and its Python wheel for the UGen300 "
            "(see docs/hailo_port.md), or use --backend cpu.") from e
    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
    return VDevice(params)


class HailoRTRunner:
    """用 HailoRT 的 InferModel API 跑一個 HEF；輸出一律取 FLOAT32（HailoRT 負責反量化）。"""

    def __init__(self, vdevice, hef_path: str | Path, name: str = "", timeout_ms: int = 10000):
        from hailo_platform import FormatType
        from hailo_platform.pyhailort.pyhailort import FormatOrder

        hef_path = str(hef_path)
        if not Path(hef_path).exists():
            raise FileNotFoundError(f"[hailo] {name} HEF not found: {hef_path} (see docs/hailo_port.md)")
        self.name = name
        self.timeout_ms = timeout_ms
        self.infer_model = vdevice.create_infer_model(hef_path)

        nms_orders = {getattr(FormatOrder, n) for n in ("HAILO_NMS", "HAILO_NMS_BY_CLASS")
                      if hasattr(FormatOrder, n)}
        self._is_nms = any(self.infer_model.output(n).format.order in nms_orders
                           for n in self.infer_model.output_names)
        for n in self.infer_model.output_names:
            self.infer_model.output(n).set_format_type(FormatType.FLOAT32)
        self._input_dtype = _np_dtype(self.infer_model.input().format.type)

        self._ctx = self.infer_model.configure()
        self.configured = self._ctx.__enter__()

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return tuple(self.infer_model.input().shape)

    @property
    def is_nms(self) -> bool:
        return self._is_nms

    def run(self, inputs: Sequence[np.ndarray]) -> list[dict[str, object]]:
        bindings_list = []
        for x in inputs:
            out_bufs = {n: np.empty(self.infer_model.output(n).shape, dtype=np.float32)
                        for n in self.infer_model.output_names}
            b = self.configured.create_bindings(output_buffers=out_bufs)
            b.input().set_buffer(np.ascontiguousarray(x, dtype=self._input_dtype))
            bindings_list.append(b)
        self.configured.run(bindings_list, self.timeout_ms)
        return [{n: b.output(n).get_buffer() for n in self.infer_model.output_names} for b in bindings_list]

    def close(self) -> None:
        if self._ctx is not None:
            self._ctx.__exit__(None, None, None)
            self._ctx = None


def _np_dtype(fmt_type) -> type:
    name = str(fmt_type).split(".")[-1].lower()
    return {"uint8": np.uint8, "uint16": np.uint16, "float32": np.float32}.get(name, np.uint8)


def _release(vdevice) -> None:
    rel = getattr(vdevice, "release", None)
    if callable(rel):
        rel()


def _resolve(path: str | Path) -> Path:
    from ..config import REPO_ROOT

    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _ms(a: float, b: float) -> float:
    return (b - a) * 1000.0


def describe_outputs(outputs: Mapping[str, object]) -> str:
    """除錯用：列出每個輸出的名稱與形狀。"""
    return ", ".join(f"{k}: {np.shape(v)}" for k, v in outputs.items())
