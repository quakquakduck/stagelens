import numpy as np
import pytest

from src.config import load_config
from src.detection.replay import RecordingBackend, ReplayBackend, load_detections, save_detections
from src.pipeline import Pipeline

from .helpers import make_person

W, H, FPS = 320, 180, 30


def synth(k: int):
    """第 k 次呼叫的合成偵測：兩個人左右擺動，每 7 次有一次沒偵測到人。"""
    if k % 7 == 3:
        return []
    s = float(np.sin(2 * np.pi * k / 20))
    return [make_person(80 + 20 * s, 30, 120), make_person(240 - 10 * s, 40, 110)]


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.k = 0

    def infer(self, frame):
        out = synth(self.k)
        self.k += 1
        return out

    def close(self):
        pass


def same(a, b):
    return (len(a) == len(b) and all(
        np.array_equal(p.keypoints, q.keypoints) and np.array_equal(p.scores, q.scores)
        and np.array_equal(p.bbox, q.bbox) and p.track_id == q.track_id for p, q in zip(a, b)))


def test_roundtrip(tmp_path):
    recs = [synth(0), [], synth(1), [make_person(100, 20, 100, track_id=5)]]
    save_detections(tmp_path / "sub" / "d.npz", recs, {"fps": 30.0, "clip": "x"})
    back, meta = load_detections(tmp_path / "sub" / "d.npz")
    assert meta == {"fps": 30.0, "clip": "x"}
    assert len(back) == 4 and all(same(a, b) for a, b in zip(recs, back))
    assert back[3][0].track_id == 5 and back[0][0].keypoints.dtype == np.float32


def test_roundtrip_no_persons(tmp_path):
    save_detections(tmp_path / "e.npz", [[], [], []], {})
    back, meta = load_detections(tmp_path / "e.npz")
    assert back == [[], [], []] and meta == {}
    save_detections(tmp_path / "z.npz", [], {"n": 0})
    assert load_detections(tmp_path / "z.npz") == ([], {"n": 0})


def test_recording_stores_copies():
    rec = RecordingBackend(FakeBackend())
    assert rec.name == "fake"
    out = rec.infer(None)
    out[0].track_id = 9
    out[0].keypoints[:] = 0
    assert rec.records[0][0].track_id == -1 and same(rec.records[0], synth(0))


def test_replay_copies_and_exhaustion():
    recs = [synth(0), synth(1)]
    rp = ReplayBackend(recs)
    assert rp.name == "replay" and rp.remaining == 2
    a = rp.infer(None)
    a[0].track_id = 4
    a[0].bbox[:] = 0
    assert recs[0][0].track_id == -1 and same(recs[0], synth(0))
    rp.infer(None)
    assert rp.calls == 2 and rp.remaining == 0
    with pytest.raises(RuntimeError, match="exhausted"):
        rp.infer(None)


def test_pipeline_replay_deterministic():
    cfg = load_config(["--set", "lighting.enabled=false", "--view", "output", "--set", "detect_every=2",
                       "--set", "framing.lead_enabled=true"])
    frame = np.zeros((H, W, 3), np.uint8)

    def run(backend):
        pipe = Pipeline(cfg, W, H, FPS, backend=backend)
        return [pipe.process(i, frame, i / FPS)[1] for i in range(60)]

    rec = RecordingBackend(FakeBackend())
    live = run(rec)
    assert len(rec.records) == 30
    r1, r2 = run(ReplayBackend(rec.records)), run(ReplayBackend(rec.records))
    for a, b, c in zip(live, r1, r2):
        assert np.array_equal(a.crop, b.crop) and np.array_equal(b.crop, c.crop)
        assert a.lead_ids == b.lead_ids == c.lead_ids
        assert [p.track_id for p in a.persons] == [p.track_id for p in b.persons]
