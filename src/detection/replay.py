"""偵測結果的錄製與重播（導播輔助模式用）。

只有錄製那一次需要 NPU：RecordingBackend 把每次 infer() 的輸出存起來，之後用
ReplayBackend 在 CPU 上依序回放，tracker 和運鏡照常跑，結果可以重現。

錄製與重播都是「每次 infer 呼叫一筆」。Hailo async 後端每次呼叫回傳的是上一個偵測幀
的結果（第一次同步），這個延遲已經包含在錄下來的序列裡，所以依呼叫順序重播就會得到
跟現場完全相同的偵測序列，不需要另外處理。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from ..datatypes import Person
from .base import PoseBackend


def _copy_persons(persons: list[Person]) -> list[Person]:
    return [Person(p.keypoints.copy(), p.scores.copy(), p.bbox.copy(), p.track_id) for p in persons]


class RecordingBackend(PoseBackend):
    """包住任何後端，每次 infer() 的輸出深拷貝存到 self.records（之後 tracker 改 track_id 不影響紀錄）。"""

    def __init__(self, inner: PoseBackend):
        self.inner = inner
        self.records: list[list[Person]] = []

    @property
    def name(self) -> str:
        return self.inner.name

    def infer(self, frame_bgr: np.ndarray) -> list[Person]:
        persons = self.inner.infer(frame_bgr)
        self.records.append(copy.deepcopy(persons))
        return persons

    def close(self) -> None:
        self.inner.close()


def save_detections(path, records: list[list[Person]], meta: dict) -> None:
    """存成 npz：counts 是每次呼叫的人數，其餘陣列依序串接所有人。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [p for rec in records for p in rec]
    if flat:
        kpts = np.stack([p.keypoints for p in flat]).astype(np.float32)
        scores = np.stack([p.scores for p in flat]).astype(np.float32)
        bbox = np.stack([p.bbox for p in flat]).astype(np.float32)
    else:                                          # 全部都沒偵測到人：保留正確形狀
        kpts = np.zeros((0, 17, 2), np.float32)
        scores = np.zeros((0, 17), np.float32)
        bbox = np.zeros((0, 4), np.float32)
    np.savez_compressed(
        path,
        counts=np.array([len(r) for r in records], dtype=np.int32),
        keypoints=kpts, scores=scores, bbox=bbox,
        track_id=np.array([p.track_id for p in flat], dtype=np.int32),
        meta=np.array(json.dumps(meta)),
    )


def load_detections(path) -> tuple[list[list[Person]], dict]:
    with np.load(path, allow_pickle=False) as z:
        counts, kpts, scores, bbox, tid = (z[k] for k in ("counts", "keypoints", "scores", "bbox", "track_id"))
        meta = json.loads(str(z["meta"]))
    records, i = [], 0
    for n in counts:
        records.append([Person(kpts[j].copy(), scores[j].copy(), bbox[j].copy(), int(tid[j]))
                        for j in range(i, i + int(n))])
        i += int(n)
    return records, meta


class ReplayBackend(PoseBackend):
    """依序回放錄下來的偵測；每次回傳新的拷貝，tracker 改 track_id 不會改到原資料。"""

    def __init__(self, records: list[list[Person]], name: str = "replay"):
        self.records = records
        self._name = name
        self.calls = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def remaining(self) -> int:
        return len(self.records) - self.calls

    def infer(self, frame_bgr: np.ndarray) -> list[Person]:
        if self.calls >= len(self.records):
            raise RuntimeError(f"replay exhausted: {len(self.records)} recorded infer calls, "
                               f"call #{self.calls + 1} requested (same detect_every / max-frames as detect?)")
        out = _copy_persons(self.records[self.calls])
        self.calls += 1
        return out
