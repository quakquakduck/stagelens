"""導播輔助模式（director-assisted，離線）：依人工指定的時間段切換預設版本，換段時平滑轉場。

segments.yaml 範例（只寫要改的段落，其餘用 default）：

    default: normal
    transition_s: 0.5
    segments:
      - {start: 13.5, end: 17.0, preset: sensitive}

MultiPresetPlanner 對每個版本各放一個 TargetPlanner，每一幀全部更新，
切換時新版本的主角判斷已經是熱的；換段後 transition_s 秒內目標做線性內插，
下游只有一台 VirtualCamera，速度 / 加速度上限會再把推拉磨平。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np
import yaml

from ..datatypes import Person
from .target import TargetPlanner

_PLAN_KEYS = {"default", "transition_s", "segments"}
_SEGMENT_KEYS = {"start", "end", "preset"}


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    preset: str


@dataclass
class DirectorPlan:
    default: str
    transition_s: float
    segments: list[Segment] = field(default_factory=list)

    def preset_at(self, t: float) -> str:
        """時間 t（秒）用哪個版本；段落涵蓋 [start, end)。"""
        for s in self.segments:
            if s.start <= t < s.end:
                return s.preset
        return self.default

    def presets(self) -> set[str]:
        return {self.default, *(s.preset for s in self.segments)}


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

    raw = data.get("segments") or []
    if not isinstance(raw, list):
        raise ValueError("segments must be a list")
    segs = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"segment {i} must be a mapping, got {item!r}")
        bad = set(item) - _SEGMENT_KEYS
        missing = _SEGMENT_KEYS - set(item)
        if bad or missing:
            raise ValueError(f"segment {i}: unknown keys {sorted(bad)}, missing keys {sorted(missing)}")
        start = _num(item["start"], f"segment {i} start")
        end = _num(item["end"], f"segment {i} end")
        if start < 0 or end <= start:
            raise ValueError(f"segment {i}: need 0 <= start < end, got start={start}, end={end}")
        if item["preset"] not in presets:
            raise ValueError(f"segment {i}: preset {item['preset']!r} not in {sorted(presets)}")
        segs.append((i, Segment(start, end, item["preset"])))

    segs.sort(key=lambda x: x[1].start)
    for (ia, a), (ib, b) in zip(segs, segs[1:]):
        if b.start < a.end:                     # 頭尾相接（end == start）可以
            raise ValueError(f"segment {ib} ({b.start}–{b.end}) overlaps segment {ia} ({a.start}–{a.end})")
    return DirectorPlan(default, transition_s, [s for _, s in segs])


def load_segments(path, presets) -> DirectorPlan:
    with open(Path(path), encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return parse_segments(data, presets)


class MultiPresetPlanner:
    """介面同 TargetPlanner（update(persons, fresh)、lead_ids），可注入 Pipeline(planner=...)。"""

    def __init__(self, W: int, H: int, fps: float, framing_cfgs: dict, plan: DirectorPlan):
        if not fps > 0:
            raise ValueError(f"director mode needs fps > 0, got {fps}")
        missing = plan.presets() - set(framing_cfgs)
        if missing:
            raise ValueError(f"plan uses preset(s) {sorted(missing)} without a config")
        self.fps, self.plan = fps, plan
        self.planners = {name: TargetPlanner(W, H, fps, cfg) for name, cfg in framing_cfgs.items()}
        self.reset()

    def update(self, persons: list[Person], fresh: bool = True) -> np.ndarray | None:
        t = self._frame / self.fps
        # 每個版本都更新（各自拿一份清單），切進來時主角判斷已經累積好
        targets = {name: p.update(list(persons), fresh) for name, p in self.planners.items()}
        active = self.plan.preset_at(t)
        if active != self.active_preset:
            self._prev, self._switch_frame = self.active_preset, self._frame
            self.active_preset = active
        self._frame += 1

        new = targets[active]
        self.lead_ids = self.planners[active].lead_ids
        if self._prev is None or self.plan.transition_s <= 0:
            self.blend = 1.0
            return new
        a = (self._frame - 1 - self._switch_frame) / (self.plan.transition_s * self.fps)
        if a >= 1.0:
            self._prev, self.blend = None, 1.0
            return new
        self.blend = float(a)
        old = targets[self._prev]
        if old is None or new is None:
            return new if new is not None else old
        return (1.0 - a) * old + a * new

    def reset(self) -> None:
        for p in self.planners.values():
            p.reset()
        self._frame = 0
        self._prev: str | None = None
        self._switch_frame = 0
        self.active_preset = self.plan.preset_at(0.0)
        self.blend = 1.0
        self.lead_ids: tuple[int, ...] = ()
