"""導播輔助模式（director-assisted，離線）：依人工指定的時間段切換預設版本，換段時平滑轉場。

segments.yaml 範例（只寫要改的段落，其餘用 default）：

    default: normal
    transition_s: 0.5
    follow_color: true        # 追焦接手時比對衣服顏色（預設開；false = 只看位置與身高）
    segments:
      - {start: 13.5, end: 17.0, preset: sensitive}
      - {start: 20.0, end: 30.0, follow: {id: 3}}                    # 只追焦 3 號
      - {start: 30.0, end: 40.0, follow: {at: 31.0, x: 820, y: 540}}  # 31 s 時框住原畫面 (820, 540) 的人

MultiPresetPlanner 對每個版本各放一個 TargetPlanner，每一幀全部更新，
切換時新版本的主角判斷已經是熱的；換段後 transition_s 秒內目標做線性內插，
下游只有一台 VirtualCamera，速度 / 加速度上限會再把推拉磨平。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np
import yaml

from ..datatypes import Person
from .appearance import hist_dist, torso_hist
from .target import TargetPlanner, valid_persons

_PLAN_KEYS = {"default", "transition_s", "segments", "follow_color"}
_SEGMENT_KEYS = {"start", "end", "preset", "follow"}
FOLLOW_LOST_S = 2.0         # 追焦對象消失超過這麼久還接不上 → 該段剩下的時間退回 default 版本
FOLLOW_MAX_DIST = 0.6       # 接手：新人中心距離 < 此值 × 原本身高
FOLLOW_MAX_DH = 0.4         # 接手：框高差 < 40%
FOLLOW_KNOWN_S = 0.5        # 跟追焦對象同框超過這麼久的人，才算「另一個人」不能接手
                            # （追蹤器換號時新號常比舊號早 0.1 s 出現，同框很短的是同一個人）
# 顏色線索（follow_color: true）
FOLLOW_MAX_COLOR = 0.45     # 接手：軀幹色彩直方圖 Bhattacharyya 距離要小於此值
FOLLOW_COLOR_W = 1.0        # 接手排序：距離 / 身高 + 此權重 × 顏色距離
FOLLOW_COLOR_UPDATE = 0.3   # 鎖定中的人顏色距離小於此值才更新參考色（避免被短暫遮擋的人污染）
FOLLOW_RELAX_S = 1.0        # 等這麼久還沒有顏色相符的人 → 退回只看位置接手（例如整個舞台換燈光顏色）


@dataclass(frozen=True)
class Follow:
    """追焦對象：指定 track id，或在 at 秒時框住原畫面座標 (x, y) 的人。"""
    id: int | None = None
    at: float | None = None
    x: float | None = None
    y: float | None = None


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    preset: str | None = None
    follow: Follow | None = None


@dataclass
class DirectorPlan:
    default: str
    transition_s: float
    segments: list[Segment] = field(default_factory=list)
    follow_color: bool = True

    def segment_at(self, t: float) -> tuple[int, Segment] | None:
        """時間 t 落在哪一段（段落涵蓋 [start, end)）；不在任何段落時回傳 None。"""
        for i, s in enumerate(self.segments):
            if s.start <= t < s.end:
                return i, s
        return None

    def preset_at(self, t: float) -> str:
        """時間 t（秒）用哪個版本；追焦段落回傳 default（追焦接不上時退回的版本）。"""
        hit = self.segment_at(t)
        return hit[1].preset if hit and hit[1].preset else self.default

    def presets(self) -> set[str]:
        return {self.default, *(s.preset for s in self.segments if s.preset)}


def _num(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def parse_segments(data: dict, presets) -> DirectorPlan:
    """dict → DirectorPlan；格式錯誤時丟 ValueError（訊息會指出第幾段）。"""
    presets = set(presets)
    if not isinstance(data, dict):
        raise ValueError("segments config must be a mapping")
    unknown = set(data) - _PLAN_KEYS
    if unknown:
        raise ValueError(f"unknown key(s) {sorted(unknown)}; allowed: {sorted(_PLAN_KEYS)}")

    default = data.get("default", "normal")
    if default not in presets:
        raise ValueError(f"default preset {default!r} not in {sorted(presets)}")
    transition_s = _num(data.get("transition_s", 0.5), "transition_s")
    if transition_s < 0:
        raise ValueError(f"transition_s must be >= 0, got {transition_s}")

    follow_color = data.get("follow_color", True)
    if not isinstance(follow_color, bool):
        raise ValueError(f"follow_color must be true or false, got {follow_color!r}")

    raw = data.get("segments") or []
    if not isinstance(raw, list):
        raise ValueError("segments must be a list")
    segs = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"segment {i} must be a mapping, got {item!r}")
        bad = set(item) - _SEGMENT_KEYS
        missing = {"start", "end"} - set(item)
        if bad or missing:
            raise ValueError(f"segment {i}: unknown keys {sorted(bad)}, missing keys {sorted(missing)}")
        if ("preset" in item) == ("follow" in item):
            raise ValueError(f"segment {i}: give exactly one of 'preset' or 'follow'")
        start = _num(item["start"], f"segment {i} start")
        end = _num(item["end"], f"segment {i} end")
        if start < 0 or end <= start:
            raise ValueError(f"segment {i}: need 0 <= start < end, got start={start}, end={end}")
        if "preset" in item:
            if item["preset"] not in presets:
                raise ValueError(f"segment {i}: preset {item['preset']!r} not in {sorted(presets)}")
            segs.append((i, Segment(start, end, preset=item["preset"])))
        else:
            segs.append((i, Segment(start, end, follow=_parse_follow(item["follow"], i, start, end))))

    segs.sort(key=lambda x: x[1].start)
    for (ia, a), (ib, b) in zip(segs, segs[1:]):
        if b.start < a.end:                     # 頭尾相接（end == start）可以
            raise ValueError(f"segment {ib} ({b.start}–{b.end}) overlaps segment {ia} ({a.start}–{a.end})")
    return DirectorPlan(default, transition_s, [s for _, s in segs], follow_color)


def _parse_follow(f, i: int, start: float, end: float) -> Follow:
    if not isinstance(f, dict):
        raise ValueError(f"segment {i}: follow must be a mapping like {{id: 3}} or {{at: 20.0, x: 820, y: 540}}")
    keys = set(f)
    if keys == {"id"}:
        if isinstance(f["id"], bool) or not isinstance(f["id"], int) or f["id"] < 0:
            raise ValueError(f"segment {i}: follow id must be a track id >= 0, got {f['id']!r}")
        return Follow(id=f["id"])
    if keys == {"at", "x", "y"}:
        at = _num(f["at"], f"segment {i} follow.at")
        if not start <= at < end:
            raise ValueError(f"segment {i}: follow.at={at} must be inside the segment [{start}, {end})")
        x, y = _num(f["x"], f"segment {i} follow.x"), _num(f["y"], f"segment {i} follow.y")
        return Follow(at=at, x=x, y=y)
    raise ValueError(f"segment {i}: follow needs either {{id}} or {{at, x, y}}, got keys {sorted(keys)}")


def load_segments(path, presets) -> DirectorPlan:
    with open(Path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return parse_segments(data, presets)


class FollowTracker:
    """一段追焦：鎖定一個 track id；id 消失時接手附近、身高相近、之前沒跟他同時出現過的新 track，
    接不上就放棄。

    events 記錄每次鎖定 / 接手 / 放棄，寫進 render_report.json，跟錯人時看這裡決定在哪補一行重新指定。
    """

    def __init__(self, follow: Follow, H: int, fps: float, cfg, use_color: bool = False):
        self.spec, self.H, self.fps, self.cfg = follow, H, fps, cfg
        self.use_color = use_color
        self.frame: np.ndarray | None = None       # 這一幀的原畫面（顏色線索用；由 MultiPresetPlanner 設定）
        self.ref: np.ndarray | None = None         # 追焦對象的參考軀幹色彩直方圖
        self.id: int | None = follow.id
        self.last: Person | None = None
        self.last_seen: float | None = None
        self.gave_up = False
        self.others: dict[int, list[float]] = {}   # id → [第一次, 最後一次] 跟追焦對象同框的時間
        self.heights: list[tuple[float, float]] = []   # 最近 1 s 的 (t, 框高)，接手時當參考身高
        self.events: list[dict] = []

    def update(self, persons: list[Person], t: float, fresh: bool) -> Person | None:
        """回傳這一幀要框的人；還沒鎖定（at 之前）或已放棄時回傳 None。"""
        if self.gave_up:
            return None
        if not fresh:
            return self.last
        valid = valid_persons(persons, self.H, self.cfg)
        if self.id is None:
            if t < self.spec.at:
                return None
            self.id = self._pick(valid, t)
        cur = next((p for p in valid if p.track_id == self.id), None)
        if cur is not None:
            self._observe(cur)
        elif self.last is not None:
            cur = self._handover(valid, t)
        if cur is not None:
            self.last, self.last_seen = cur, t
            self.heights = [(ht, h) for ht, h in self.heights if t - ht <= 1.0] + [(t, cur.bbox[3] - cur.bbox[1])]
            for p in valid:
                if p.track_id != self.id:
                    self.others.setdefault(p.track_id, [t, t])[1] = t
            return cur
        if self.last_seen is None:
            self.last_seen = t                      # 指定的 id 一開始就不在：同樣給 FOLLOW_LOST_S 的寬限
        if t - self.last_seen > FOLLOW_LOST_S:
            self.gave_up = True
            self.events.append({"t": round(t, 3), "event": "give_up", "id": self.id})
            return None
        return self.last                            # 暫時看不到：鏡頭停在最後的位置

    def _pick(self, valid: list[Person], t: float) -> int:
        x, y = self.spec.x, self.spec.y
        hits = [p for p in valid if p.bbox[0] <= x <= p.bbox[2] and p.bbox[1] <= y <= p.bbox[3]]
        if not hits:
            hint = ", ".join(f"id {p.track_id} at ({(p.bbox[0] + p.bbox[2]) / 2:.0f}, "
                             f"{(p.bbox[1] + p.bbox[3]) / 2:.0f})" for p in valid) or "nobody"
            raise ValueError(f"follow at {self.spec.at}s: no performer box contains ({x:.0f}, {y:.0f}); "
                             f"visible: {hint}")
        # 好幾個框都包含這點時選中心最近的
        best = min(hits, key=lambda p: np.hypot((p.bbox[0] + p.bbox[2]) / 2 - x, (p.bbox[1] + p.bbox[3]) / 2 - y))
        self.events.append({"t": round(t, 3), "event": "pick", "id": best.track_id, "point": [float(x), float(y)]})
        return best.track_id

    def _hist(self, p: Person) -> np.ndarray | None:
        if not self.use_color or self.frame is None:
            return None
        return torso_hist(self.frame, p)

    def _observe(self, p: Person) -> None:
        """鎖定中的人：建立 / 緩慢更新參考色（燈光漸變時跟著變）。"""
        h = self._hist(p)
        if h is None:
            return
        if self.ref is None:
            self.ref = h
        elif hist_dist(h, self.ref) < FOLLOW_COLOR_UPDATE:
            r = 0.9 * self.ref + 0.1 * h
            self.ref = r / r.sum()

    def _handover(self, valid: list[Person], t: float) -> Person | None:
        lb = self.last.bbox
        # 參考身高取最近 1 s 的最大框高：人被擋住前最後幾幀的關鍵點框會縮小（實測 clip B 270 → 183 px），
        # 用最後一幀當基準會把距離和身高門檻一起縮小、接不上重新出現的人。
        lc = np.array([(lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2])
        lh = max(h for _, h in self.heights)
        cands = []                                  # (人, 中心距離 / 參考身高)
        for p in valid:
            seen = self.others.get(p.track_id)
            if seen is not None and seen[1] - seen[0] >= FOLLOW_KNOWN_S:
                continue
            c, h = np.array([(p.bbox[0] + p.bbox[2]) / 2, (p.bbox[1] + p.bbox[3]) / 2]), p.bbox[3] - p.bbox[1]
            d = float(np.hypot(*(c - lc)))
            if d < FOLLOW_MAX_DIST * lh and abs(h - lh) < FOLLOW_MAX_DH * lh:
                cands.append((p, d / lh))
        if not cands:
            return None
        event = {"t": round(t, 3), "event": "handover", "from": self.id}
        if self.ref is None or self.frame is None:          # 沒有顏色線索：原本的「最近的人」
            best, dn = min(cands, key=lambda c: c[1])
        else:
            scored = []
            for p, dn in cands:
                h = self._hist(p)
                dc = hist_dist(h, self.ref) if h is not None else None
                scored.append((p, dn, dc, h))
            ok = [c for c in scored if c[2] is not None and c[2] < FOLLOW_MAX_COLOR]
            if ok:
                best, dn, dc, _ = min(ok, key=lambda c: c[1] + FOLLOW_COLOR_W * c[2])
                event["color"] = round(dc, 3)
            elif t - self.last_seen >= FOLLOW_RELAX_S:
                # 一直等不到顏色相符的人（燈光整體變色、背對鏡頭…）：退回只看位置，並以新的人重建參考色
                best, dn, dc, h = min(scored, key=lambda c: c[1])
                event["color"] = None if dc is None else round(dc, 3)
                event["relaxed"] = True
                self.ref = h
            else:
                return None                                  # 附近的人顏色都不像：先停住鏡頭等
        event.update(to=best.track_id, dist_h=round(float(dn), 3))
        self.events.append(event)
        self.id = best.track_id
        return best


class MultiPresetPlanner:
    """介面同 TargetPlanner（update(persons, fresh)、lead_ids），可注入 Pipeline(planner=...)。

    來源（source）可以是版本名稱或某一段追焦（"follow:<段號>"）；換來源時目標在 transition_s 內線性內插。
    追焦段落用 default 版本的設定、關掉主角選擇，只把追焦對象交給 TargetPlanner。
    """

    def __init__(self, W: int, H: int, fps: float, framing_cfgs: dict, plan: DirectorPlan):
        if not fps > 0:
            raise ValueError(f"director mode needs fps > 0, got {fps}")
        missing = plan.presets() - set(framing_cfgs)
        if missing:
            raise ValueError(f"plan uses preset(s) {sorted(missing)} without a config")
        self.W, self.H, self.fps, self.plan = W, H, fps, plan
        self.planners = {name: TargetPlanner(W, H, fps, cfg) for name, cfg in framing_cfgs.items()}
        fcfg = copy.deepcopy(framing_cfgs[plan.default])
        fcfg.lead_enabled = False
        self.follow_cfg = fcfg
        self.reset()

    def update(self, persons: list[Person], fresh: bool = True) -> np.ndarray | None:
        t = self._frame / self.fps
        # 每個版本都更新（各自拿一份清單），切進來時主角判斷已經累積好
        targets = {name: p.update(list(persons), fresh) for name, p in self.planners.items()}
        self._last.update(targets)

        source, lead_ids = self.plan.preset_at(t), None
        hit = self.plan.segment_at(t)
        if hit is not None and hit[1].follow is not None:
            i, seg = hit
            if i not in self.follows:
                self.follows[i] = FollowTracker(seg.follow, self.H, self.fps, self.follow_cfg,
                                                use_color=self.plan.follow_color)
                self.follow_planners[i] = TargetPlanner(self.W, self.H, self.fps, self.follow_cfg)
            self.follows[i].frame = self.frame
            who = self.follows[i].update(persons, t, fresh)
            if who is not None:
                key = f"follow:{i}"
                self._last[key] = self.follow_planners[i].update([who], fresh)
                source, lead_ids = key, (who.track_id,)

        if source != self.active_preset:
            self._prev, self._switch_frame = self.active_preset, self._frame
            self.active_preset = source
        self._frame += 1

        new = self._last.get(source)
        self.lead_ids = lead_ids if lead_ids is not None else self.planners[source].lead_ids
        if self._prev is None or self.plan.transition_s <= 0:
            self.blend = 1.0
            return new
        a = (self._frame - 1 - self._switch_frame) / (self.plan.transition_s * self.fps)
        if a >= 1.0:
            self._prev, self.blend = None, 1.0
            return new
        self.blend = float(a)
        old = self._last.get(self._prev)          # 追焦段結束後沿用它最後的目標做內插
        if old is None or new is None:
            return new if new is not None else old
        return (1.0 - a) * old + a * new

    def set_frame(self, frame: np.ndarray) -> None:
        """Pipeline 每幀在 update() 前呼叫：追焦的顏色線索需要原畫面。"""
        self.frame = frame

    def follow_events(self) -> list[dict]:
        return [dict(e, segment=i) for i, f in sorted(self.follows.items()) for e in f.events]

    def reset(self) -> None:
        for p in self.planners.values():
            p.reset()
        self._frame = 0
        self.frame: np.ndarray | None = None
        self._prev: str | None = None
        self._switch_frame = 0
        self.active_preset = self.plan.preset_at(0.0)
        self.blend = 1.0
        self.lead_ids: tuple[int, ...] = ()
        self._last: dict[str, np.ndarray | None] = {}
        self.follows: dict[int, FollowTracker] = {}
        self.follow_planners: dict[int, TargetPlanner] = {}
