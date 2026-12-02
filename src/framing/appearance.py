"""追焦用的外觀線索：軀幹（肩—髖）區域的 HSV 色彩直方圖。

只在導播輔助模式（離線）用來判斷「換號後新出現的人是不是同一個」：
IoU 追蹤器在舞者交錯、快速移動時會換號，只靠位置與身高接手時，
附近穿著不同的人也可能被接走。比較衣服顏色可以擋掉大部分這種情況。

限制：整個舞台換成單色燈光（剪影、全紅 / 全藍）時，大家的顏色會一起變，
這時線索失效；FollowTracker 會在等不到顏色相符的人時退回只看位置。
"""
from __future__ import annotations

import cv2
import numpy as np

from ..datatypes import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, Person

BINS = (12, 4, 4)                      # H, S, V
RANGES = [0, 180, 0, 256, 0, 256]
HUE_SHIFT = 180 // BINS[0] // 2        # 半格色相
MIN_SIDE = 6                           # 軀幹區域小於這個像素就不算


def torso_rect(p: Person, W: int, H: int) -> tuple[int, int, int, int] | None:
    """軀幹區域 (x0, y0, x1, y1)：肩、髖關鍵點都可見時用關鍵點，否則用人物框上半段中間。"""
    vis = p.visible()
    idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
    shoulders = [i for i in (L_SHOULDER, R_SHOULDER) if vis[i]]
    hips = [i for i in (L_HIP, R_HIP) if vis[i]]
    if shoulders and hips:
        pts = p.keypoints[[i for i in idx if vis[i]]]
        x0, x1 = pts[:, 0].min(), pts[:, 0].max()
        y0 = p.keypoints[shoulders, 1].mean()
        y1 = p.keypoints[hips, 1].mean()
        if y1 < y0:                     # 倒立 / 地板動作：上下顛倒
            y0, y1 = y1, y0
        w = x1 - x0
        if w < 0.25 * (y1 - y0):        # 側身時肩寬很窄：至少取軀幹高的一半寬
            cx, w = (x0 + x1) / 2, 0.5 * (y1 - y0)
            x0, x1 = cx - w / 2, cx + w / 2
        x0, x1 = x0 + 0.1 * w, x1 - 0.1 * w
    else:
        bx0, by0, bx1, by1 = p.bbox
        bw, bh = bx1 - bx0, by1 - by0
        x0, x1 = bx0 + 0.25 * bw, bx1 - 0.25 * bw
        y0, y1 = by0 + 0.2 * bh, by0 + 0.55 * bh
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        return None
    return x0, y0, x1, y1


def torso_hist(frame: np.ndarray, p: Person) -> np.ndarray | None:
    """正規化（總和 1）的 H×S×V 直方圖；區域太小時回傳 None。"""
    H, W = frame.shape[:2]
    r = torso_rect(p, W, H)
    if r is None:
        return None
    x0, y0, x1, y1 = r
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    # 紅色色相在 0 / 180 兩端繞回：平移半格，讓紅色落在同一格中間（否則深淺不同的紅會被分到頭尾兩格）
    hsv[..., 0] = (hsv[..., 0].astype(np.int16) + HUE_SHIFT) % 180
    h = cv2.calcHist([hsv], [0, 1, 2], None, list(BINS), RANGES).astype(np.float32)
    s = float(h.sum())
    return h / s if s > 0 else None


def hist_dist(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya 距離：0 = 完全相同，1 = 完全不重疊。"""
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
