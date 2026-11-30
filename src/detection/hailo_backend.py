"""Stage II：ASUS UGen300（Hailo-10H）後端。

模型：Hailo Model Zoo v5.5.0 預先編譯好的 hailo10h `yolov8m_pose.hef`（單階段：人物框 + 17 點 COCO 關鍵點），
用 `scripts/download_models.py --hailo` 下載。NPU 跑整個網路，CPU 只做 letterbox、反量化、DFL 解碼和 NMS（numpy / OpenCV）。

輸出保持 HEF 原生的 UINT8/UINT16，不讓 HailoRT 轉 FLOAT32：HailoRT 在 host 端整張反量化每次多花約 12 ms，
這裡先用量化後的分數門檻篩掉絕大多數 anchor，只對留下的幾十列做反量化。

解碼邏輯參考 hailo-ai/hailo-apps（MIT License）
`hailo_apps/python/standalone_apps/pose_estimation/pose_estimation_utils.py`，改寫成預先算好網格、整批向量化的版本。

輸出走 `persons_from_arrays`，跟 rtmlib 後端格式完全一致，framing / lighting / overlay / output 不用改。
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..datatypes import Person
from .base import PoseBackend, persons_from_arrays

REG_MAX = 16                 # DFL bins（yolov8：64 = 4 邊 × 16）
STRIDES = (8, 16, 32)
N_KPTS = 17
PAD_VALUE = 114


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class YoloPoseDecoder:
    """yolov8-pose 的 9 個輸出 tensor（3 尺度 × box/score/kpt）→ 模型輸入座標系的框、分數、關鍵點。"""

    def __init__(self, input_hw: tuple[int, int], score_thr: float = 0.4,
                 nms_iou: float = 0.6, max_det: int = 20,
                 quant: dict[tuple[int, ...], tuple[float, float]] | None = None):
        """quant：輸出 shape (H,W,C) → (scale, zero_point)；None 表示輸入已經是浮點數。"""
        self.input_hw = input_hw
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.max_det = max_det
        h, w = input_hw
        centers, strides = [], []
        for s in STRIDES:
            gy, gx = np.meshgrid(np.arange(h // s), np.arange(w // s), indexing="ij")
            centers.append(np.stack([(gx.ravel() + 0.5) * s, (gy.ravel() + 0.5) * s], 1))
            strides.append(np.full(gx.size, s, np.float32))
        self.centers = np.concatenate(centers).astype(np.float32)      # (A,2)
        self.strides = np.concatenate(strides)                          # (A,)
        self.bins = np.arange(REG_MAX, dtype=np.float32)

        # 每個 anchor 對應的反量化參數（三個尺度各自不同）
        quant = quant or {}
        def per_anchor(ch: int) -> tuple[np.ndarray, np.ndarray]:
            sc, zp = [], []
            for s in STRIDES:
                q = quant.get((h // s, w // s, ch), (1.0, 0.0))
                n = (h // s) * (w // s)
                sc.append(np.full(n, q[0], np.float32))
                zp.append(np.full(n, q[1], np.float32))
            return np.concatenate(sc), np.concatenate(zp)
        self.q_box = per_anchor(4 * REG_MAX)
        self.q_score = per_anchor(1)
        self.q_kpt = per_anchor(N_KPTS * 3)

    def split_outputs(self, outputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """依 shape 找出各尺度的 box(64) / score(1) / kpt(51)，依 stride 8→32 串接成 (A,·)。"""
        by_shape = {}
        for a in outputs.values():
            a = np.asarray(a)
            if a.ndim == 4:
                a = a[0]
            by_shape[a.shape] = a
        h, w = self.input_hw
        boxes, scores, kpts = [], [], []
        for s in STRIDES:
            gh, gw = h // s, w // s
            boxes.append(by_shape[(gh, gw, 4 * REG_MAX)].reshape(-1, 4 * REG_MAX))
            scores.append(by_shape[(gh, gw, 1)].reshape(-1))
            kpts.append(by_shape[(gh, gw, N_KPTS * 3)].reshape(-1, N_KPTS * 3))
        return np.concatenate(boxes), np.concatenate(scores), np.concatenate(kpts)

    def decode(self, outputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """回傳 bboxes (N,4 xyxy)、det_scores (N,)、keypoints (N,17,2)、kpt_scores (N,17)，座標在模型輸入空間。"""
        raw_box, raw_score, raw_kpt = self.split_outputs(outputs)
        sc, zp = self.q_score
        score = (raw_score.astype(np.float32) - zp) * sc   # 模型輸出的類別分數已經過 sigmoid
        keep = np.flatnonzero(score > self.score_thr)
        if keep.size == 0:
            return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                    np.zeros((0, N_KPTS, 2), np.float32), np.zeros((0, N_KPTS), np.float32))
        score = score[keep]
        sc, zp = self.q_box
        raw_box = (raw_box[keep].astype(np.float32) - zp[keep, None]) * sc[keep, None]
        sc, zp = self.q_kpt
        raw_kpt = (raw_kpt[keep].astype(np.float32) - zp[keep, None]) * sc[keep, None]
        ctr, stride = self.centers[keep], self.strides[keep][:, None]

        # DFL：每邊 16 bins 做 softmax 取期望值 → 中心到四邊的距離
        d = raw_box.reshape(-1, 4, REG_MAX)
        d = np.exp(d - d.max(-1, keepdims=True))
        dist = (d / d.sum(-1, keepdims=True)) @ self.bins * stride       # (n,4) l,t,r,b
        boxes = np.concatenate([ctr - dist[:, :2], ctr + dist[:, 2:]], 1)

        k = raw_kpt.reshape(-1, N_KPTS, 3)
        kxy = k[..., :2] * 2.0 * stride[:, :, None] + (ctr[:, None, :] - 0.5 * stride[:, :, None])
        kconf = _sigmoid(k[..., 2])

        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), score.tolist(), self.score_thr, self.nms_iou)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)[: self.max_det]
        return (boxes[idx].astype(np.float32), score[idx].astype(np.float32),
                kxy[idx].astype(np.float32), kconf[idx].astype(np.float32))


def letterbox(frame: np.ndarray, size_hw: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    """等比例縮放後置中補邊；回傳 (影像, 縮放倍率, (pad_x, pad_y))，用來把座標換回原圖。"""
    h, w = frame.shape[:2]
    th, tw = size_hw
    s = min(tw / w, th / h)
    nw, nh = round(w * s), round(h * s)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    px, py = (tw - nw) // 2, (th - nh) // 2
    out = np.full((th, tw, 3), PAD_VALUE, np.uint8)
    out[py:py + nh, px:px + nw] = resized
    return out, s, (float(px), float(py))


class _Slot:
    """一組 input/output buffer + bindings；async 模式用兩組輪流（一組在 NPU 上跑時另一組可以準備下一幀）。"""

    def __init__(self, cim, model, np_dtype):
        ih, iw = model.input().shape[:2]
        self.input = np.empty((ih, iw, 3), np.uint8)
        self.outputs = {o.name: np.empty(o.shape, np_dtype(o)) for o in model.outputs}
        self.bindings = cim.create_bindings()
        self.bindings.input().set_buffer(self.input)
        for n, a in self.outputs.items():
            self.bindings.output(n).set_buffer(a)
        self.job = None
        self.scale = 1.0
        self.pad = np.zeros(2, np.float32)


class HailoBackend(PoseBackend):
    """async_infer=True（預設）：infer(frame) 把這一幀送進 NPU 後立刻回傳「上一次」送進去那幀的結果，
    NPU 推論和中間幀的 CPU 工作（裁切、打光、編碼）重疊。代價是姿態結果晚一個偵測週期
    （detect_every=2、60 fps 來源約 33 ms），對平滑過的運鏡影響很小。第一次呼叫會同步等結果。
    async_infer=False：每次呼叫同步等這一幀的結果。"""

    def __init__(self, hef_path: str | Path, score_thr: float = 0.4, nms_iou: float = 0.6,
                 max_det: int = 20, async_infer: bool = True, timeout_ms: int = 5000):
        try:
            from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice
        except ImportError as e:  # pragma: no cover - 依環境而定
            raise RuntimeError(
                "hailo_platform not found. Install the HailoRT 5.5.0 Python wheel (cp312) into this "
                "environment; see docs/ugen300.md.") from e
        hef_path = Path(hef_path)
        if not hef_path.is_file():
            raise FileNotFoundError(f"HEF not found: {hef_path} (run: python scripts/download_models.py --hailo)")

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self._vdevice = VDevice(params)
        self._model = self._vdevice.create_infer_model(str(hef_path))
        self._model.set_batch_size(1)
        self._configured = self._model.configure()
        self._cim = self._configured.__enter__()

        def np_dtype(o):
            return np.uint16 if o.format.type == FormatType.UINT16 else (
                np.float32 if o.format.type == FormatType.FLOAT32 else np.uint8)
        quant = {tuple(o.shape): (float(o.quant_infos[0].qp_scale), float(o.quant_infos[0].qp_zp))
                 for o in self._model.outputs if o.format.type != FormatType.FLOAT32}

        self.async_infer = async_infer
        self._slots = [_Slot(self._cim, self._model, np_dtype) for _ in range(2 if async_infer else 1)]
        self._next = 0
        self._pending: _Slot | None = None
        self._input_hw = tuple(self._model.input().shape[:2])
        self._timeout_ms = timeout_ms
        self.decoder = YoloPoseDecoder(self._input_hw, score_thr, nms_iou, max_det, quant)
        self.name = f"hailo ({hef_path.stem}{', async' if async_infer else ''})"

    def _submit(self, frame_bgr: np.ndarray) -> _Slot:
        slot = self._slots[self._next]
        self._next = (self._next + 1) % len(self._slots)
        img, slot.scale, (px, py) = letterbox(frame_bgr, self._input_hw)
        slot.pad[:] = (px, py)
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=slot.input)
        if self.async_infer:
            self._cim.wait_for_async_ready(self._timeout_ms)
            slot.job = self._cim.run_async([slot.bindings])
        else:
            self._cim.run([slot.bindings], self._timeout_ms)
        return slot

    def _collect(self, slot: _Slot) -> list[Person]:
        if slot.job is not None:
            slot.job.wait(self._timeout_ms)
            slot.job = None
        _, _, kxy, kconf = self.decoder.decode(slot.outputs)
        return persons_from_arrays((kxy - slot.pad) / slot.scale, kconf)

    def infer(self, frame_bgr: np.ndarray) -> list[Person]:
        if not self.async_infer:
            return self._collect(self._submit(frame_bgr))
        if self._pending is None:
            # 第一次呼叫沒有上一幀可回傳：同步拿這一幀的結果，再把同一幀送進去當作 in-flight，之後開始 pipelining
            persons = self._collect(self._submit(frame_bgr))
            self._pending = self._submit(frame_bgr)
            return persons
        prev, self._pending = self._pending, self._submit(frame_bgr)
        return self._collect(prev)

    def close(self) -> None:
        for slot in getattr(self, "_slots", []):
            if slot.job is not None:
                try:
                    slot.job.wait(self._timeout_ms)
                except Exception:
                    pass
                slot.job = None
        if getattr(self, "_configured", None) is not None:
            self._configured.__exit__(None, None, None)
            self._configured = None
        if getattr(self, "_vdevice", None) is not None:
            self._vdevice.release()
            self._vdevice = None
