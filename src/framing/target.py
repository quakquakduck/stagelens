"""(a) 由關鍵點算出這一幀「理想」的裁切目標 (cx, cy, crop_w)。"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..datatypes import MIN_KEYPOINTS, Person
from .lead import LeadSelector


def valid_persons(persons: list[Person], H: int, cfg) -> list[Person]:
    """可見關鍵點 ≥ 5 且 bbox 高度 ≥ 畫面高度 min_person_h 的人。"""
    return [p for p in persons
            if p.visible().sum() >= MIN_KEYPOINTS and (p.bbox[3] - p.bbox[1]) >= cfg.min_person_h * H]


def raw_box(persons: list[Person], W: int, H: int, cfg) -> tuple[np.ndarray, bool, int] | None:
    """有效人物可見關鍵點的外框（未留白）、是否為全景、有效人數。沒人時回傳 None。"""
    valid = valid_persons(persons, H, cfg)
    if not valid:
        return None
    pts = np.concatenate([p.keypoints[p.visible()] for p in valid])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    box = np.array([x0, y0, x1, y1], dtype=np.float64)
    full = bool(x1 - x0 > cfg.spread_full * W)
    return box, full, len(valid)


def full_crop_w(W: int, H: int, aspect: float) -> float:
    """原畫面內放得下、符合輸出比例的最大裁切寬度（「全景」）。

    輸出比例跟原畫面相同時就是 W；橫式原片輸出直式（9:16）時是全高的直條 H × aspect。
    放大倍率都以這個寬度為 1x 計算。
    """
    return float(min(W, H * aspect))


def pad_box(box: np.ndarray, full: bool, W: int, H: int, cfg, pad_side: float | None = None) -> np.ndarray:
    if full:
        # 全景：最大的合比例裁切框，以人群中心為準（比例同原畫面時就是整張畫面）
        cw = full_crop_w(W, H, cfg.aspect)
        cx = float(np.clip((box[0] + box[2]) / 2, cw / 2, W - cw / 2))
        return np.array([cx - cw / 2, 0.0, cx + cw / 2, float(H)])
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    side = cfg.pad_side if pad_side is None else pad_side
    # 頭頂要多留：關鍵點最高只到眼睛 / 耳朵，不加會切頭
    return np.array([x0 - side * w, y0 - cfg.pad_top * h,
                     x1 + side * w, y1 + cfg.pad_bottom * h], dtype=np.float64)


def subject_box(persons: list[Person], W: int, H: int, cfg) -> np.ndarray | None:
    """所有有效人物的外框 + 留白；人太分散時回傳全景。沒人時回傳 None。"""
    r = raw_box(persons, W, H, cfg)
    return None if r is None else pad_box(r[0], r[1], W, H, cfg)


def box_to_target(box: np.ndarray, W: int, H: int, cfg, zoom_max: float | None = None) -> np.ndarray:
    """外框 → 符合輸出比例、縮放受限的 (cx, cy, crop_w)。"""
    x0, y0, x1, y1 = box
    crop_w = max(x1 - x0, (y1 - y0) * cfg.aspect)
    zmax = cfg.zoom_max if zoom_max is None else zoom_max
    cw_max = full_crop_w(W, H, cfg.aspect)
    crop_w = float(np.clip(crop_w, cw_max / zmax, cw_max))
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, crop_w])


def compute_target(persons: list[Person], W: int, H: int, cfg) -> np.ndarray | None:
    """回傳 (cx, cy, crop_w)；沒人時回傳 None。不含時間窗，見 TargetPlanner。"""
    box = subject_box(persons, W, H, cfg)
    return None if box is None else box_to_target(box, W, H, cfg)


def target_to_rect(target: np.ndarray, aspect: float) -> np.ndarray:
    cx, cy, cw = target
    ch = cw / aspect
    return np.array([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2])


class TargetPlanner:
    """大動作放寬：取最近 burst_window_s 秒內所有目標框的聯集。

    跳躍、伸展手腳時畫面立刻放大，但動作結束後不會馬上縮回去；
    偵測偶爾漏掉一兩次時也會沿用時間窗內的框，不會觸發「跟丟」。
    """

    def __init__(self, W: int, H: int, fps: float, cfg):
        self.W, self.H, self.cfg = W, H, cfg
        self.window = max(1, round(cfg.burst_window_s * fps))
        self._history: deque[tuple[int, np.ndarray]] = deque()
        self._frame = 0
        # 主角選擇（預設關閉）：關閉時 update() 與原本的程式路徑完全相同
        self.fps = fps
        self.lead = LeadSelector(cfg) if getattr(cfg, "lead_enabled", False) else None
        if self.lead is not None and not fps > 0:
            raise ValueError(f"lead selection needs fps > 0, got {fps}")
        self.lead_ids: tuple[int, ...] = ()
        self._last_fresh: int | None = None
        self.group = False

    def update(self, persons: list[Person], fresh: bool = True) -> np.ndarray | None:
        """fresh：persons 是否為這一幀的新偵測（隔幀推論時中間幀沿用舊結果，不更新動作能量）。"""
        if self.lead is not None:
            persons = self._select_lead(persons, fresh)
        r = raw_box(persons, self.W, self.H, self.cfg)
        if r is not None:
            self._history.append((self._frame, *r))
        while self._history and self._history[0][0] <= self._frame - self.window:
            self._history.popleft()
        self._frame += 1
        if not self._history:
            self.group = False
            return None
        # 群體模式：時間窗內最多有 group_min_people 人以上 → 放大上限降低、左右多留白。
        # 用時間窗內的最大人數，人數在門檻附近跳動時不會來回推拉；主角模式只框 1–2 人，不會觸發。
        gmin = getattr(self.cfg, "group_min_people", 0)
        self.group = bool(gmin) and max(n for *_, n in self._history) >= gmin
        side = self.cfg.group_pad_side if self.group else None
        boxes = np.array([pad_box(b, full, self.W, self.H, self.cfg, side) for _, b, full, _ in self._history])
        union = np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])
        return box_to_target(union, self.W, self.H, self.cfg,
                             self.cfg.group_zoom_max if self.group else None)

    def _select_lead(self, persons: list[Person], fresh: bool) -> list[Person]:
        valid = valid_persons(persons, self.H, self.cfg)
        if fresh:
            dt = (self._frame - self._last_fresh) / self.fps if self._last_fresh is not None else 0.0
            self._last_fresh = self._frame
            self.lead_ids = self.lead.update(valid, dt)
        lead = [p for p in valid if p.track_id in self.lead_ids]
        return lead if lead else persons

    def reset(self) -> None:
        self._history.clear()
        self._frame = 0
        self.group = False
        if self.lead is not None:
            self.lead.reset()
            self.lead_ids = ()
            self._last_fresh = None
