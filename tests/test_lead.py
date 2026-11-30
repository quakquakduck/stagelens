import dataclasses

import numpy as np
import pytest

from src.config import load_config
from src.datatypes import FrameResult
from src.framing.target import TargetPlanner, compute_target
from src.utils.metrics import QualityMetrics, head_cut

from .helpers import H, W, make_person

FPS = 30


@pytest.fixture
def lead_cfg(framing_cfg):
    return dataclasses.replace(framing_cfg, lead_enabled=True)


def wave(k: int) -> float:
    return float(np.sin(2 * np.pi * k / FPS))          # 1 Hz 左右擺動


def stage(k: int, mover_amp: float = 60.0, side_amp: float = 0.0, with_mover: bool = True):
    """一幀：中間 track 1 左右擺動（振幅 mover_amp px），兩側 track 0 / 2（振幅 side_amp）。"""
    s = wave(k)
    persons = [make_person(300 + s * side_amp, 400, 400, track_id=0),
               make_person(1600 - s * side_amp, 400, 400, track_id=2)]
    if with_mover:
        persons.insert(1, make_person(960 + s * mover_amp, 400, 400, track_id=1))
    return persons


def run(planner, frames, start=0, **kw):
    out = None
    for k in range(start, start + frames):
        out = planner.update(stage(k, **kw))
    return out


def test_single_mover_becomes_lead(lead_cfg, framing_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    run(planner, int(0.5 * FPS))
    assert planner.lead_ids == ()                        # 還沒滿 lead_on_s
    target = run(planner, 2 * FPS, start=int(0.5 * FPS))
    assert planner.lead_ids == (1,)
    group = compute_target(stage(0), W, H, framing_cfg)
    assert target[2] < 0.6 * group[2]                     # 收到主角身上


def test_everyone_moving_no_lead(lead_cfg, framing_cfg):
    on = TargetPlanner(W, H, FPS, lead_cfg)
    off = TargetPlanner(W, H, FPS, framing_cfg)
    for k in range(3 * FPS):
        a = on.update(stage(k, side_amp=60.0))
        b = off.update(stage(k, side_amp=60.0))
        assert on.lead_ids == ()
        assert np.allclose(a, b)


def test_short_pause_keeps_lead_long_pause_returns_to_group(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    run(planner, 4 * FPS)
    assert planner.lead_ids == (1,)
    for k in range(FPS):                                  # 停 1 秒 < 視窗 + lead_off_s
        planner.update(stage(0, mover_amp=0.0))
        assert planner.lead_ids == (1,)
    run(planner, 2 * FPS)
    assert planner.lead_ids == (1,)
    run(planner, 4 * FPS, mover_amp=0.0)                  # 停 4 秒
    assert planner.lead_ids == ()


def test_short_burst_before_min_hold_does_not_switch(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    k = 0
    while planner.lead_ids == ():
        planner.update(stage(k))
        k += 1
    assert planner.lead_ids == (1,)
    for _ in range(int(0.3 * FPS)):                       # 旁邊的人短暫（0.3 秒）大動作，主角還沒滿 min_hold
        s = wave(k)
        persons = stage(k)
        persons[0] = make_person(300 + s * 240, 400, 400, track_id=0)
        planner.update(persons)
        k += 1
        assert planner.lead_ids == (1,)
    run(planner, 2 * FPS, start=k)
    assert planner.lead_ids == (1,)


def test_sustained_stronger_challenger_switches_after_min_hold(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    k = 0
    while planner.lead_ids == ():
        planner.update(stage(k))
        k += 1
    for i in range(3 * FPS):                              # 剛選定就出現更強、持續的挑戰者
        s = wave(k)
        persons = stage(k)
        persons[0] = make_person(300 + s * 240, 400, 400, track_id=0)
        planner.update(persons)
        k += 1
        if i < 2 * FPS - 1:
            assert 1 in planner.lead_ids                  # min_hold 之前舊主角不退出
    assert planner.lead_ids == (0,)


def test_duo_among_static_side_performers(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    persons = None
    for k in range(3 * FPS):
        persons = stage(k) + [make_person(1200 - wave(k) * 60, 400, 400, track_id=3),
                              make_person(1800, 400, 400, track_id=4)]
        target = planner.update(persons)
    assert set(planner.lead_ids) == {1, 3}
    assert np.allclose(target, compute_target(persons[1:2] + persons[3:4], W, H, lead_cfg), atol=60)


def test_more_movers_than_max_group_frames_everyone(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    for k in range(3 * FPS):
        persons = stage(k) + [make_person(1200 - wave(k) * 60, 400, 400, track_id=3),
                              make_person(700 + wave(k) * 60, 400, 400, track_id=4)] + \
            [make_person(x, 400, 400, track_id=5 + i) for i, x in enumerate((100, 1800, 1400))]
        planner.update(persons)
    assert len(planner.lead.ratio) == 8 and planner.lead_ids == ()


def test_lead_disappears_falls_back_to_group(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    run(planner, 3 * FPS)
    assert planner.lead_ids == (1,)
    target = planner.update(stage(0, with_mover=False))
    assert planner.lead_ids == ()
    assert np.allclose(target, compute_target(stage(0, with_mover=False), W, H, lead_cfg))


def test_flag_off_is_default_and_identical(framing_cfg):
    assert framing_cfg.lead_enabled is False
    off = TargetPlanner(W, H, FPS, framing_cfg)
    assert off.lead is None
    never = dataclasses.replace(framing_cfg, lead_enabled=True, lead_ratio_on=1e9)
    on = TargetPlanner(W, H, FPS, never)
    for k in range(3 * FPS):
        a = off.update(stage(k), fresh=k % 2 == 0)
        b = on.update(stage(k), fresh=k % 2 == 0)
        assert np.allclose(a, b)
        assert off.lead_ids == ()


def test_stale_frames_do_not_change_energy(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    run(planner, FPS // 2)
    energy, t = dict(planner.lead.energy), planner.lead._t
    planner.update(stage(1, mover_amp=200.0), fresh=False)
    assert planner.lead.energy == energy and planner.lead._t == t


def test_detect_every_dt_uses_frames_since_last_fresh(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    persons = stage(0)
    for k in range(6):
        if k % 2 == 0:
            persons = stage(k // 2)
        planner.update(persons, fresh=k % 2 == 0)
    assert np.isclose(planner.lead._t, 2 / FPS * 2)       # 3 次新偵測，第一次 dt = 0


def test_lead_ratio_validation():
    with pytest.raises(SystemExit):
        load_config(["--set", "framing.lead_ratio_on=1.2", "--set", "framing.lead_ratio_off=1.4"])
    cfg = load_config([])
    assert cfg.framing.lead_enabled is False


def test_head_cut_metric():
    p = make_person(960, 300, 600)
    eyes_y = p.keypoints[1, 1]
    assert not head_cut(p, (600, 0, 1300, 1080))
    assert head_cut(p, (600, eyes_y - 5, 1300, 1080))     # 頭頂被切
    assert head_cut(p, (950, 0, 1700, 1080))              # 一側眼耳超出左邊（但人大半在框內）
    assert not head_cut(p, (1400, 0, 1900, 1080))         # 人完全在框外：不算


def test_quality_metrics_lead_and_head_cut(framing_cfg):
    m = QualityMetrics(W, H, framing_cfg)
    p = make_person(960, 300, 600, track_id=3)
    eyes_y = float(p.keypoints[1, 1])
    m.update(FrameResult(0, 0.0, [p], crop=np.array([400, 0, 1520, 630.0]), lead_ids=(3,)))
    m.update(FrameResult(1, 0.5, [p], crop=np.array([400, eyes_y - 5, 1520, eyes_y + 625]), lead_ids=()))
    q = m.summary()
    assert q["head_cut_ratio"] == 0.5
    assert q["lead_active_ratio"] == 0.5
    assert q["lead_complete_ratio"] == 0.0                # 框底 630 切到腳
    assert m.per_second()[0]["lead"] == 0.5
