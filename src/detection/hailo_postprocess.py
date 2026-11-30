"""Hailo 後端的前後處理：純 numpy / OpenCV，不依賴 hailo_platform，可在任何電腦上測試。

UGen300（Hailo-10H）只跑模型主幹；以下步驟留在 host CPU：

偵測（YOLOX）
    letterbox → [NPU: backbone + head convs] → 組裝三個尺度 → grid decode → NMS → 還原座標
    或：HEF 內含 Hailo NMS → decode_hailo_nms → 還原座標
姿態（RTMPose）
    仿射裁切 → [NPU] → SimCC argmax → 還原座標

每個函式都對照 rtmlib 的實作（YOLOX.preprocess/postprocess、RTMPose.preprocess/postprocess），
確保 Hailo 後端與 cpu/cuda 後端的輸出一致；tests/test_hailo_postprocess.py 會直接比對兩者。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import cv2
import numpy as np

YOLOX_STRIDES = (8, 16, 32)
PAD_VALUE = 114                 # YOLOX letterbox 的填充灰階值（與 rtmlib 相同）

# RTMPose 的影像正規化（BGR 輸入，與 rtmlib 相同）。編譯 HEF 時建議把它寫進 model script，
# 讓 NPU 直接吃 uint8；若沒有，設定 hailo.pose_normalize_on_host: true 由 host 處理。
POSE_MEAN = (123.675, 116.28, 103.53)
POSE_STD = (58.395, 57.12, 57.375)
POSE_BBOX_PADDING = 1.25
SIMCC_SPLIT_RATIO = 2.0


# ---------------------------------------------------------------------------
# 偵測：前處理
# ---------------------------------------------------------------------------

@dataclass
class Letterbox:
    """letterbox 參數：原圖座標 = (模型輸入座標 - pad) / ratio。"""
    ratio: float
    pad_x: float = 0.0
    pad_y: float = 0.0

    def to_original(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        out = np.asarray(boxes_xyxy, dtype=np.float32).copy()
        out[..., [0, 2]] -= self.pad_x
        out[..., [1, 3]] -= self.pad_y
        return out / self.ratio


def letterbox(img: np.ndarray, input_hw: tuple[int, int], center: bool = False) -> tuple[np.ndarray, Letterbox]:
    """等比縮放後補灰邊到 input_hw。

    center=False：圖貼左上角，與 rtmlib YOLOX.preprocess 完全相同（Stage I 的 YOLOX 用這個）。
    center=True：置中補邊，Hailo Model Zoo / 官方範例的模型多半用這種。
    """
    in_h, in_w = input_hw
    if img.shape[:2] == (in_h, in_w):
        return img.copy(), Letterbox(1.0)
    ratio = min(in_h / img.shape[0], in_w / img.shape[1])
    new_w, new_h = int(img.shape[1] * ratio), int(img.shape[0] * ratio)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    out = np.full((in_h, in_w, img.shape[2]), PAD_VALUE, dtype=np.uint8)
    px = (in_w - new_w) // 2 if center else 0
    py = (in_h - new_h) // 2 if center else 0
    out[py:py + new_h, px:px + new_w] = resized
    return out, Letterbox(ratio, float(px), float(py))


# ---------------------------------------------------------------------------
# 偵測：YOLOX 原始輸出（DFC 在 head convs 截斷時）
# ---------------------------------------------------------------------------

def squeeze_batch(a: np.ndarray) -> np.ndarray:
    """去掉開頭的 batch 維度（Hailo 給 (H,W,C)，模擬器可能給 (1,H,W,C)）。"""
    a = np.asarray(a)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    return a


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def group_yolox_outputs(outputs: Mapping[str, np.ndarray], input_hw: tuple[int, int],
                        strides: Sequence[int] = YOLOX_STRIDES) -> list[dict[str, np.ndarray]]:
    """把 Hailo 的 9 個 NHWC 輸出依尺度分組，並辨認 reg / obj / cls。

    辨認規則只看形狀，不依賴輸出名稱（DFC 產生的名稱每次編譯可能不同）：
    - 空間大小 (input/stride) 決定尺度；
    - 4 通道是 reg；
    - 剩下兩個：通道數 > 1 的是 cls；若都是 1 通道（單類別「人」），分數是 sigmoid(a)*sigmoid(b)，
      兩者交換結果相同，所以不必區分。
    回傳依 strides 排序的 [{"reg": (H,W,4), "obj": (H,W,1), "cls": (H,W,C)}, ...]。
    """
    in_h, in_w = input_hw
    by_hw: dict[tuple[int, int], list[np.ndarray]] = {}
    for name, arr in outputs.items():
        a = squeeze_batch(arr)
        if a.ndim != 3:
            raise ValueError(f"YOLOX output {name!r} has shape {np.shape(arr)}, expected (H, W, C)")
        by_hw.setdefault(a.shape[:2], []).append(a)

    levels = []
    for s in strides:
        hw = (in_h // s, in_w // s)
        group = by_hw.pop(hw, None)
        if group is None or len(group) != 3:
            found = {k: [g.shape for g in v] for k, v in by_hw.items()}
            raise ValueError(f"stride {s}: expected 3 outputs of size {hw}, got "
                             f"{[g.shape for g in group] if group else 'none'} (other sizes: {found})")
        reg = [g for g in group if g.shape[2] == 4]
        rest = [g for g in group if g.shape[2] != 4]
        if len(reg) != 1 or len(rest) != 2:
            raise ValueError(f"stride {s}: cannot identify reg (4 channels) among {[g.shape for g in group]}")
        rest.sort(key=lambda g: g.shape[2])          # 1 通道的放前面當 obj
        levels.append({"reg": reg[0], "obj": rest[0], "cls": rest[1]})
    if by_hw:
        raise ValueError(f"unexpected YOLOX outputs with sizes {list(by_hw)}")
    return levels


def assemble_yolox(levels: Sequence[Mapping[str, np.ndarray]], logits: bool = True) -> np.ndarray:
    """三個尺度 → (N, 5+C)，排列與 YOLOX ONNX 的扁平輸出相同（尺度由小 stride 到大，各自 row-major）。

    欄位：[x, y, w, h（尚未 decode）, obj, cls...]，obj/cls 已過 sigmoid。
    logits=False 表示 HEF 已在 NPU 上做完 sigmoid。
    """
    rows = []
    for lv in levels:
        reg, obj, cls = (np.asarray(lv[k], dtype=np.float32) for k in ("reg", "obj", "cls"))
        if logits:
            obj, cls = sigmoid(obj), sigmoid(cls)
        h, w = reg.shape[:2]
        rows.append(np.concatenate([reg, obj, cls], axis=2).reshape(h * w, -1))
    return np.concatenate(rows, axis=0)


def yolox_grid_decode(raw: np.ndarray, input_hw: tuple[int, int],
                      strides: Sequence[int] = YOLOX_STRIDES) -> tuple[np.ndarray, np.ndarray]:
    """(N, 5+C) → (模型輸入座標的 xyxy 框 (N,4), 各類別分數 (N,C))。與 rtmlib YOLOX.postprocess 相同。"""
    in_h, in_w = input_hw
    grids, exp_strides = [], []
    for s in strides:
        xv, yv = np.meshgrid(np.arange(in_w // s), np.arange(in_h // s))
        g = np.stack((xv, yv), 2).reshape(-1, 2)
        grids.append(g)
        exp_strides.append(np.full((g.shape[0], 1), s))
    grids = np.concatenate(grids, 0).astype(np.float32)
    exp_strides = np.concatenate(exp_strides, 0).astype(np.float32)
    if raw.shape[0] != grids.shape[0]:
        raise ValueError(f"YOLOX output has {raw.shape[0]} anchors, expected {grids.shape[0]} for input {input_hw}")

    xy = (raw[:, :2] + grids) * exp_strides
    wh = np.exp(raw[:, 2:4]) * exp_strides
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)
    scores = raw[:, 4:5] * raw[:, 5:]
    return boxes, scores


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """單類別 NMS（與 rtmlib 相同，含 +1 像素的面積慣例）。"""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= iou_thr)[0] + 1]
    return keep


def select_person_boxes(boxes: np.ndarray, scores: np.ndarray, class_id: int,
                        score_thr: float, iou_thr: float, max_det: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """取出指定類別（人）的框：門檻 → NMS → 依分數排序，最多 max_det 個。"""
    s = scores[:, class_id]
    m = s > score_thr
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    b, s = boxes[m], s[m]
    keep = nms(b, s, iou_thr)[:max_det]
    return b[keep].astype(np.float32), s[keep].astype(np.float32)


def decode_yolox(outputs: Mapping[str, np.ndarray], input_hw: tuple[int, int], lb: Letterbox, *,
                 class_id: int = 0, score_thr: float = 0.3, iou_thr: float = 0.5,
                 logits: bool = True, max_det: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """YOLOX 原始輸出（dict，9 個 NHWC 或 1 個 (N,5+C)）→ 原圖座標的人物框 (M,4) 與分數 (M,)。"""
    if len(outputs) == 1:                      # 已經是扁平的 (N, 5+C)（例如 ONNX 模擬或 DFC 保留了 concat）
        only = np.asarray(next(iter(outputs.values())), dtype=np.float32)
        raw = only.reshape(-1, only.shape[-1]).copy()
        if logits:
            raw[:, 4:] = sigmoid(raw[:, 4:])
    else:
        raw = assemble_yolox(group_yolox_outputs(outputs, input_hw), logits=logits)
    boxes, scores = yolox_grid_decode(raw, input_hw)
    boxes, s = select_person_boxes(boxes, scores, class_id, score_thr, iou_thr, max_det)
    return lb.to_original(boxes), s


# ---------------------------------------------------------------------------
# 偵測：HEF 內含 Hailo NMS（Model Zoo 的偵測模型多半如此）
# ---------------------------------------------------------------------------

def parse_hailo_nms(buffer, num_classes: int | None = None) -> list[np.ndarray]:
    """Hailo NMS（BY_CLASS，FLOAT32）輸出 → 每個類別一個 (k, 5) 陣列 [ymin, xmin, ymax, xmax, score]，座標 0–1。

    接受兩種形式：
    - HailoRT Python 已拆好的 list（每類別一個 (k,5) 陣列；官方範例拿到的就是這種）；
    - 扁平 float 緩衝區：每個類別依序為 [count, count×5 個數值]。
    """
    if isinstance(buffer, (list, tuple)):
        if len(buffer) == 1 and isinstance(buffer[0], (list, tuple)):   # batch 維度
            buffer = buffer[0]
        return [np.asarray(c, dtype=np.float32).reshape(-1, 5) for c in buffer]

    flat = np.asarray(buffer, dtype=np.float32).ravel()
    out, i = [], 0
    while i < flat.size and (num_classes is None or len(out) < num_classes):
        n = int(round(flat[i]))
        i += 1
        if n < 0 or i + 5 * n > flat.size:
            raise ValueError(f"malformed Hailo NMS buffer at offset {i - 1} (count={n})")
        out.append(flat[i:i + 5 * n].reshape(n, 5))
        i += 5 * n
        if num_classes is None and n == 0 and not flat[i:].any():
            break                                # 其餘是補零
    return out


def decode_hailo_nms(buffer, input_hw: tuple[int, int], lb: Letterbox, *, class_id: int = 0,
                     score_thr: float = 0.3, max_det: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Hailo NMS 輸出 → 原圖座標的人物框 (M,4) 與分數 (M,)。"""
    per_class = parse_hailo_nms(buffer)
    if class_id >= len(per_class):
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    det = per_class[class_id]
    det = det[det[:, 4] > score_thr]
    det = det[np.argsort(-det[:, 4])][:max_det]
    in_h, in_w = input_hw
    boxes = np.stack([det[:, 1] * in_w, det[:, 0] * in_h, det[:, 3] * in_w, det[:, 2] * in_h], axis=1)
    return lb.to_original(boxes), det[:, 4].astype(np.float32)


# ---------------------------------------------------------------------------
# 姿態：RTMPose
# ---------------------------------------------------------------------------

@dataclass
class PoseCrop:
    image: np.ndarray        # (H, W, 3) uint8 BGR，或 normalize=True 時為 float32
    center: np.ndarray       # (2,)
    scale: np.ndarray        # (2,) 已調成模型輸入比例後的 bbox 尺寸


def _third_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = a - b
    return b + np.array([-d[1], d[0]], dtype=np.float32)


def pose_warp_matrix(center: np.ndarray, scale: np.ndarray, output_wh: tuple[int, int]) -> np.ndarray:
    """rtmlib get_warp_matrix（rot=0、shift=0）的等價版本。"""
    dst_w, dst_h = output_wh
    src = np.zeros((3, 2), np.float32)
    dst = np.zeros((3, 2), np.float32)
    src[0] = center
    src[1] = center + np.array([0.0, scale[0] * -0.5], np.float32)
    src[2] = _third_point(src[0], src[1])
    dst[0] = [dst_w * 0.5, dst_h * 0.5]
    dst[1] = dst[0] + np.array([0.0, dst_w * -0.5], np.float32)
    dst[2] = _third_point(dst[0], dst[1])
    return cv2.getAffineTransform(src, dst)


def pose_crop(img: np.ndarray, bbox_xyxy: np.ndarray, input_wh: tuple[int, int],
              normalize: bool = False, padding: float = POSE_BBOX_PADDING) -> PoseCrop:
    """把一個人物框仿射到 RTMPose 輸入大小。與 rtmlib RTMPose.preprocess 相同。

    normalize=False（預設）：回傳 uint8，正規化交給 HEF 內的 normalization layer。
    """
    x1, y1, x2, y2 = np.asarray(bbox_xyxy, dtype=np.float64)[:4]
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5])
    scale = np.array([x2 - x1, y2 - y1]) * padding

    w, h = input_wh
    aspect = w / h
    bw, bh = scale
    scale = np.array([bw, bw / aspect]) if bw > bh * aspect else np.array([bh * aspect, bh])

    warp = pose_warp_matrix(center.astype(np.float32), scale.astype(np.float32), (w, h))
    crop = cv2.warpAffine(img, warp, (int(w), int(h)), flags=cv2.INTER_LINEAR)
    if normalize:
        crop = ((crop - np.array(POSE_MEAN)) / np.array(POSE_STD)).astype(np.float32)
    return PoseCrop(crop, center, scale)


def normalize_simcc(a: np.ndarray, num_keypoints: int = 17) -> np.ndarray:
    """把 SimCC 輸出整理成 (K, L)。Hailo 可能給 (1,K,L)、(K,L)、(K,1,L)、(L,K) 等形式。"""
    a = np.asarray(a, dtype=np.float32)
    a = a.reshape([d for d in a.shape if d != 1] or [1])
    if a.ndim != 2:
        raise ValueError(f"SimCC output must be 2-D after squeezing, got shape {a.shape}")
    if a.shape[0] != num_keypoints and a.shape[1] == num_keypoints:
        a = a.T
    if a.shape[0] != num_keypoints:
        raise ValueError(f"SimCC output shape {a.shape} does not have {num_keypoints} keypoints")
    return a


def split_simcc(outputs: Mapping[str, np.ndarray], input_wh: tuple[int, int],
                split_ratio: float = SIMCC_SPLIT_RATIO, num_keypoints: int = 17) -> tuple[np.ndarray, np.ndarray]:
    """從兩個輸出中依長度分出 simcc_x（W×ratio）與 simcc_y（H×ratio）。"""
    if len(outputs) != 2:
        raise ValueError(f"RTMPose must have 2 outputs (simcc_x, simcc_y), got {list(outputs)}")
    arrs = [normalize_simcc(a, num_keypoints) for a in outputs.values()]
    lx, ly = int(round(input_wh[0] * split_ratio)), int(round(input_wh[1] * split_ratio))
    by_len = {a.shape[1]: a for a in arrs}
    if lx in by_len and ly in by_len and lx != ly:
        return by_len[lx], by_len[ly]
    if lx == ly:                                   # 正方形輸入無法用長度區分，依輸出名稱順序
        names = list(outputs)
        ix = next((i for i, n in enumerate(names) if "x" in n.lower().split("/")[-1]), 0)
        return arrs[ix], arrs[1 - ix]
    raise ValueError(f"SimCC lengths {[a.shape[1] for a in arrs]} do not match expected x={lx}, y={ly}")


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, crop: PoseCrop, input_wh: tuple[int, int],
                 split_ratio: float = SIMCC_SPLIT_RATIO) -> tuple[np.ndarray, np.ndarray]:
    """(K,Lx)、(K,Ly) → 原圖座標關鍵點 (K,2) 與分數 (K,)。與 rtmlib RTMPose.postprocess 相同。"""
    x_locs = np.argmax(simcc_x, axis=1)
    y_locs = np.argmax(simcc_y, axis=1)
    locs = np.stack((x_locs, y_locs), axis=-1).astype(np.float32)
    vals = 0.5 * (np.amax(simcc_x, axis=1) + np.amax(simcc_y, axis=1))
    locs[vals <= 0.0] = -1

    kpts = locs / split_ratio
    kpts = kpts / np.asarray(input_wh, dtype=np.float64) * crop.scale
    kpts = kpts + crop.center - crop.scale / 2
    return kpts.astype(np.float32), vals.astype(np.float32)
