"""運鏡 / 燈光量化指標（寫進 docs/benchmarks.md）。

| 指標         | 算法                                                     |
|--------------|----------------------------------------------------------|
| 主體完整率   | 有效人物的可見關鍵點全部落在裁切框內的幀數比例           |
| 平順度       | 裁切中心二階差分（加速度）的平均絕對值，越低越穩         |
| 平均放大倍率 | 全景寬度 / 裁切寬度（全景 = min(W, H×輸出比例)；同比例時就是 W） |
| 臉部過曝比例 | 臉部 ROI 中 L > highlight_thr 的像素比例，修正前 vs 後   |
| 切頭比例     | 分母：有有效人物的幀（subject_frames）。分子：其中有在畫面 |
|              | 內的人（≥50% 可見關鍵點在框內）頭部關鍵點（0–4）超出左右 |
|              | 或下緣，或頭頂（最高頭部點 − 8% 框高，最多到原畫面頂端）  |
|              | 高於裁切框上緣的幀                                       |
| 主角完整率   | 有選定主角的幀中，主角可見關鍵點全部在框內的比例         |
| 邊緣擁擠率   | 有效人物的幀中，有畫面內的人（≥50% 可見關鍵點在框內）人物 |
|              | 框距裁切框左右邊 < 3% 框寬或超出的幀；裁切框已貼原畫面邊 |
|              | 的那一側不算（沒辦法再往外）                             |
| 腳底貼邊率   | 同上，人物框下緣距裁切框下緣 < 2% 框高或超出             |
"""
from __future__ import annotations

import numpy as np

from collections import defaultdict

from ..datatypes import FrameResult, Person
from ..framing.target import full_crop_w, valid_persons


class QualityMetrics:
    def __init__(self, W: int, H: int, framing_cfg):
        self.W, self.H, self.cfg = W, H, framing_cfg
        self.cw_max = full_crop_w(W, H, framing_cfg.aspect)   # 放大倍率的 1x
        self.centers: list[tuple[float, float]] = []
        self.zooms: list[float] = []
        self.subject_frames = 0
        self.complete_frames = 0
        self.face_before: list[float] = []
        self.face_after: list[float] = []
        self.cut_frames = 0
        self.edge_frames = 0
        self.bottom_frames = 0
        self.lead_frames = 0          # 有選定主角的幀
        self.lead_seen_frames = 0     # 其中主角在有效人物裡
        self.lead_complete_frames = 0
        self.frames = 0
        self._per_s: dict[int, list] = defaultdict(lambda: [0.0, 0, 0])   # 秒 → [zoom 總和, 幀數, 主角幀數]

    def update(self, res: FrameResult) -> None:
        if res.crop is None:
            return
        x0, y0, x1, y1 = res.crop
        self.centers.append(((x0 + x1) / 2, (y0 + y1) / 2))
        self.zooms.append(self.cw_max / (x1 - x0))

        valid = valid_persons(res.persons, self.H, self.cfg)
        if valid:
            self.subject_frames += 1
            pts = np.concatenate([p.keypoints[p.visible()] for p in valid])
            inside = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).all()
            self.complete_frames += int(inside)
            self.cut_frames += int(any(head_cut(p, res.crop) for p in valid))
            side, bottom = edge_tight(valid, res.crop, self.W, self.H)
            self.edge_frames += int(side)
            self.bottom_frames += int(bottom)

        self.frames += 1
        sec = self._per_s[int(res.timestamp)] if np.isfinite(res.timestamp) else [0.0, 0, 0]
        sec[0] += self.zooms[-1]
        sec[1] += 1
        if res.lead_ids:
            self.lead_frames += 1
            sec[2] += 1
            lead = [p for p in valid if p.track_id in res.lead_ids]
            if lead:
                self.lead_seen_frames += 1
                pts = np.concatenate([p.keypoints[p.visible()] for p in lead])
                self.lead_complete_frames += int(((pts[:, 0] >= x0) & (pts[:, 0] <= x1)
                                                  & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)).all())

        for f in res.faces:
            if f.over_after is not None:
                self.face_before.append(f.over_before)
                self.face_after.append(f.over_after)

    def per_second(self) -> list[dict]:
        """每秒的平均放大倍率、主角幀比例與幀數 n（只寫進 JSON）。"""
        return [{"s": k, "n": v[1], "zoom": v[0] / v[1], "lead": v[2] / v[1]} for k, v in sorted(self._per_s.items())]

    def summary(self) -> dict[str, float | None]:
        c = np.array(self.centers, dtype=np.float64).reshape(-1, 2)
        jerk = np.linalg.norm(np.diff(c, n=2, axis=0), axis=1) if len(c) >= 3 else np.zeros(0)
        return {
            "subject_complete_ratio": self.complete_frames / self.subject_frames if self.subject_frames else None,
            "subject_frames": self.subject_frames,
            "smoothness_px": float(jerk.mean()) if len(jerk) else None,
            "smoothness_pct_w": float(jerk.mean() / self.W * 100) if len(jerk) else None,
            "mean_zoom": float(np.mean(self.zooms)) if self.zooms else None,
            "zoom_p10": float(np.percentile(self.zooms, 10)) if self.zooms else None,
            "zoom_p50": float(np.percentile(self.zooms, 50)) if self.zooms else None,
            "zoom_p90": float(np.percentile(self.zooms, 90)) if self.zooms else None,
            "head_cut_ratio": self.cut_frames / self.subject_frames if self.subject_frames else None,
            "edge_tight_ratio": self.edge_frames / self.subject_frames if self.subject_frames else None,
            "bottom_tight_ratio": self.bottom_frames / self.subject_frames if self.subject_frames else None,
            "lead_active_ratio": self.lead_frames / self.frames if self.frames else None,
            "lead_complete_ratio": (self.lead_complete_frames / self.lead_seen_frames
                                    if self.lead_seen_frames else None),
            "face_samples": len(self.face_before),
            "face_overexposed_before": float(np.mean(self.face_before)) if self.face_before else None,
            "face_overexposed_after": float(np.mean(self.face_after)) if self.face_after else None,
        }


HEAD = slice(0, 5)        # COCO 0–4：鼻、眼、耳
HEAD_TOP_PAD = 0.08       # 頭部最高關鍵點（眼 / 耳）往上到頭頂的距離，以框高計


def head_cut(p: Person, crop) -> bool:
    """這個人在畫面內（≥50% 可見關鍵點在框內）且頭被切到。完全在框外的人不算。"""
    x0, y0, x1, y1 = crop
    vis = p.visible()
    pts = p.keypoints[vis]
    if not len(pts):
        return False
    inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
    if inside.mean() < 0.5:
        return False
    head = p.keypoints[HEAD][vis[HEAD]]
    if not len(head):
        return False
    if ((head[:, 0] < x0) | (head[:, 0] > x1) | (head[:, 1] > y1)).any():
        return True
    # 頭頂估計最多到原畫面頂端：原畫面本來就切到的頭不算裁切造成的
    top = max(float(head[:, 1].min() - HEAD_TOP_PAD * (p.bbox[3] - p.bbox[1])), 0.0)
    return bool(top < y0)


EDGE_MARGIN = 0.03        # 人物框到裁切框左右邊至少要留框寬的 3%
BOTTOM_MARGIN = 0.02      # 腳底到裁切框下緣至少要留框高的 2%


def edge_tight(persons: list[Person], crop, W: int, H: int) -> tuple[bool, bool]:
    """(左右貼邊, 腳底貼邊)：只看在畫面內的人；裁切框已經貼原畫面邊的那一側不算。"""
    x0, y0, x1, y1 = crop
    mx, my = EDGE_MARGIN * (x1 - x0), BOTTOM_MARGIN * (y1 - y0)
    side = bottom = False
    for p in persons:
        pts = p.keypoints[p.visible()]
        if not len(pts):
            continue
        inside = (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        if inside.mean() < 0.5:
            continue
        bx0, _, bx1, by1 = p.bbox
        if (x0 > 1 and bx0 < x0 + mx) or (x1 < W - 1 and bx1 > x1 - mx):
            side = True
        if y1 < H - 1 and by1 > y1 - my:
            bottom = True
    return side, bottom
