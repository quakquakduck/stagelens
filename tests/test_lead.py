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


def until_lead(planner, limit=5 * FPS):
    """跑到出現主角為止（有上限，回歸時不會卡住），回傳下一個 k。"""
    for k in range(limit):
        planner.update(stage(k))
        if planner.lead_ids:
            return k + 1
    raise AssertionError("no lead selected")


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


@pytest.mark.parametrize("min_hold, keeps", [(2.0, True), (0.0, False)])
def test_burst_longer_than_off_s_needs_min_hold(lead_cfg, min_hold, keeps):
    """旁邊的人剛好在主角選定後大動作 1.5 秒（> lead_off_s = 0.5）：
    min_hold = 2 時舊主角撐住；min_hold = 0 時同一段會退出（證明測到的是 min_hold）。"""
    cfg = dataclasses.replace(lead_cfg, lead_off_s=0.5, lead_min_hold_s=min_hold)
    planner = TargetPlanner(W, H, FPS, cfg)
    k = until_lead(planner)
    assert planner.lead_ids == (1,)
    dropped = False
    for _ in range(int(1.5 * FPS)):
        persons = stage(k)
        persons[0] = make_person(300 + wave(k) * 240, 400, 400, track_id=0)
        planner.update(persons)
        k += 1
        dropped |= 1 not in planner.lead_ids
    assert dropped is not keeps


def test_sustained_stronger_challenger_switches_after_min_hold(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    k = until_lead(planner)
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


def test_more_movers_than_max_group_frames_everyone(lead_cfg, framing_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    off = TargetPlanner(W, H, FPS, framing_cfg)
    for k in range(3 * FPS):
        persons = stage(k) + [make_person(1200 - wave(k) * 60, 400, 400, track_id=3),
                              make_person(700 + wave(k) * 60, 400, 400, track_id=4)] + \
            [make_person(x, 400, 400, track_id=5 + i) for i, x in enumerate((100, 1800, 1400))]
        target = planner.update(persons)
        group = off.update(persons)
    assert sorted(planner.lead._lead) == [1, 3, 4]        # 三個人都達標，但超過 lead_max_group = 2
    assert planner.lead_ids == ()
    assert np.allclose(target, group)                     # 框全體
    assert all(st[0] == 0.0 for st in planner.lead._lead.values())   # 框全體期間不累積 min_hold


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


def test_detect_every_matches_every_frame(lead_cfg):
    """detect_every = 2（中間幀沿用舊結果、fresh=False）：時間軸、能量與主角都和每幀偵測一致。"""
    every1 = TargetPlanner(W, H, FPS, lead_cfg)
    every2 = TargetPlanner(W, H, FPS, lead_cfg)
    persons = None
    for k in range(3 * FPS):
        every1.update(stage(k))
        if k % 2 == 0:
            persons = stage(k)
        every2.update(persons, fresh=k % 2 == 0)
        if k == FPS // 2:
            assert every2.lead.energy                     # 已過 lead_lag_s，有能量
    last_fresh = (3 * FPS - 1) // 2 * 2
    assert np.isclose(every2.lead._t, last_fresh / FPS)
    assert every1.lead_ids == every2.lead_ids == (1,)
    for t, e in every1.lead.energy.items():
        assert np.isclose(every2.lead.energy[t], e, rtol=0.15, atol=0.02)


def test_on_s_exact_despite_float_accumulation(lead_cfg):
    """30 次 dt = 1/30 相加 < 1.0；lead_on_s = 1.0 仍應在剛好 30 次後成立（EPS 容差）。"""
    from src.framing.lead import LeadSelector
    sel = LeadSelector(dataclasses.replace(lead_cfg, lead_on_s=1.0))
    hot = None
    for k in range(4 * FPS):
        sel.update(stage(k), 1 / FPS if k else 0.0)
        if 1 in sel._on and sel._on[1] > 0 and hot is None:
            hot = k
        if sel.lead_ids:
            break
    assert sel.lead_ids == (1,) and k - hot == FPS - 1


def test_nan_keypoints_do_not_poison_others(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    for k in range(3 * FPS):
        persons = stage(k)
        bad = persons[0]
        bad.keypoints[3] = np.nan
        if k % 7 == 0:
            bad.bbox[3] = np.nan
        planner.update(persons)
    assert all(np.isfinite(v) for v in planner.lead.energy.values())
    assert all(np.isfinite(v) for v in planner.lead.ratio.values())
    assert planner.lead_ids == (1,)


def test_reset_behaves_like_new_planner(lead_cfg):
    used = TargetPlanner(W, H, FPS, lead_cfg)
    run(used, 3 * FPS, mover_amp=120.0)
    used.reset()
    new = TargetPlanner(W, H, FPS, lead_cfg)
    for k in range(3 * FPS):
        a, b = used.update(stage(k)), new.update(stage(k))
        assert np.allclose(a, b) and used.lead_ids == new.lead_ids
    assert used._frame == new._frame


def test_pipeline_flag_off_identical_and_detect_every(monkeypatch):
    """整條 Pipeline（假 backend，detect_every = 2）：開關關閉 vs 開啟但永不觸發，裁切與 HUD 完全相同；
    真的開啟時選到中間的人，HUD 顯示主角。"""
    from src.pipeline import Pipeline

    class FakeBackend:
        name = "fake"

        def __init__(self):
            self.k = 0

        def infer(self, frame):
            out = stage(self.k)
            self.k += 2
            return out

        def close(self):
            pass

    def make(*sets):
        cfg = load_config(["--set", "lighting.enabled=false", "--set", "detect_every=2", *sets])
        return Pipeline(cfg, W, H, FPS, backend=FakeBackend())

    off = make()
    never = make("--set", "framing.lead_enabled=true", "--set", "framing.lead_ratio_on=1000000000.0")
    on = make("--set", "framing.lead_enabled=true")
    frame = np.zeros((H, W, 3), np.uint8)
    for i in range(3 * FPS):
        _, ra = off.process(i, frame, i / FPS)
        _, rb = never.process(i, frame, i / FPS)
        _, rc = on.process(i, frame, i / FPS)
        assert np.array_equal(ra.crop, rb.crop) and ra.lead_ids == rb.lead_ids == ()
        assert off.hud_lines(3)[-1] == never.hud_lines(3)[-1]
    assert rc.lead_ids == (1,) and "lead #1" in on.hud_lines(3)[-1]


@pytest.mark.parametrize("sets", [
    ["framing.lead_ratio_on=1.2", "framing.lead_ratio_off=1.4"],
    ["framing.lead_min_energy=0"],
    ["framing.lead_window_s=0"],
    ["framing.lead_lag_s=-0.1"],
    ["framing.lead_min_hold_s=-1"],
    ["framing.lead_max_group=0"],
])
def test_lead_param_validation(sets):
    with pytest.raises(SystemExit):
        load_config([a for kv in sets for a in ("--set", kv)])


def test_lead_defaults():
    cfg = load_config([])
    assert cfg.framing.lead_enabled is False


def test_head_cut_metric():
    p = make_person(960, 300, 600)
    eyes_y = p.keypoints[1, 1]
    assert not head_cut(p, (600, 0, 1300, 1080))
    assert head_cut(p, (600, eyes_y - 5, 1300, 1080))     # 頭頂被切
    assert head_cut(p, (950, 0, 1700, 1080))              # 一側眼耳超出左邊（但人大半在框內）
    assert not head_cut(p, (1400, 0, 1900, 1080))         # 人完全在框外：不算
    # 頭頂估計超出原畫面頂端、裁切框也貼著頂端：不是裁切造成的，不算
    top = make_person(960, 10, 600)
    assert not head_cut(top, (600, 0, 1300, 1080))
    assert head_cut(top, (600, 5, 1300, 1080))
    # 倒立：頭在下面，被框的下緣切到
    inv = make_person(960, 300, 600)
    inv.keypoints[:, 1] = 1200 - inv.keypoints[:, 1]
    assert not head_cut(inv, (600, 0, 1300, 1080))
    assert head_cut(inv, (600, 0, 1300, 850))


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
    assert m.per_second() == [{"s": 0, "n": 2, "zoom": 1920 / 1120, "lead": 0.5}]


def test_quality_metrics_lead_complete_with_side_performer_cut(framing_cfg):
    """主角完整、旁邊的人故意被切掉：主角完整率 100%，全體完整率 0%；每秒統計分開兩秒，含幀數。"""
    m = QualityMetrics(W, H, framing_cfg)
    lead, side = make_person(960, 300, 600, track_id=3), make_person(1700, 300, 600, track_id=4)
    crop = np.array([500, 0, 1420, 1080 * 920 / 1920 * 1920 / 920])
    crop[3] = 1000.0
    for i in range(6):
        m.update(FrameResult(i, i / 4, [lead, side], crop=crop, lead_ids=(3,) if i < 4 else ()))
    q = m.summary()
    assert q["lead_complete_ratio"] == 1.0 and q["subject_complete_ratio"] == 0.0
    assert q["lead_active_ratio"] == 4 / 6
    assert [(d["s"], d["n"], d["lead"]) for d in m.per_second()] == [(0, 4, 1.0), (1, 2, 0.0)]
    m.update(FrameResult(6, float("nan"), [lead], crop=crop))        # 非有限時間戳：不進每秒統計
    assert sum(d["n"] for d in m.per_second()) == 6


# ---------- 姿態線索（敏感版，lead_posture） ----------

def posture_stage(k: int, soloist_h: float = 400.0, side_h: float = 200.0, side_amp: float = 40.0):
    """獨舞者 track 1 站著幾乎不動（高 soloist_h），三個陪襯者蹲著（高 side_h）且左右擺動。"""
    s = wave(k)
    floor = 900.0
    return [make_person(300 + s * side_amp, floor - side_h, side_h, track_id=0),
            make_person(960, floor - soloist_h, soloist_h, track_id=1),
            make_person(1300 - s * side_amp, floor - side_h, side_h, track_id=2),
            make_person(1650 + s * side_amp, floor - side_h, side_h, track_id=3)]


def run_posture(planner, frames, start=0, **kw):
    for k in range(start, start + frames):
        planner.update(posture_stage(k, **kw))


@pytest.fixture
def sensitive_cfg(framing_cfg):
    return dataclasses.replace(framing_cfg, lead_enabled=True, lead_posture=True, lead_ratio_on=1.3)


def test_still_soloist_not_caught_without_posture(lead_cfg):
    planner = TargetPlanner(W, H, FPS, lead_cfg)
    run_posture(planner, 3 * FPS)
    assert planner.lead_ids == ()                         # 原本的限制：只看動作抓不到


def test_still_soloist_caught_with_posture(sensitive_cfg):
    planner = TargetPlanner(W, H, FPS, sensitive_cfg)
    run_posture(planner, int(0.5 * FPS))
    assert planner.lead_ids == ()                         # 還沒滿 lead_on_s
    run_posture(planner, 2 * FPS, start=int(0.5 * FPS))
    assert planner.lead_ids == (1,)


def test_posture_lead_held_while_still_standing(sensitive_cfg):
    planner = TargetPlanner(W, H, FPS, sensitive_cfg)
    run_posture(planner, 8 * FPS)                         # 遠超過 min_hold + off_s，仍站著 → 不退出
    assert planner.lead_ids == (1,)


def test_posture_lead_exits_when_group_stands(sensitive_cfg):
    planner = TargetPlanner(W, H, FPS, sensitive_cfg)
    run_posture(planner, 3 * FPS)
    assert planner.lead_ids == (1,)
    run_posture(planner, 5 * FPS, start=3 * FPS, side_h=400.0)   # 全員站起來
    assert planner.lead_ids == ()


def test_posture_needs_three_people(sensitive_cfg):
    planner = TargetPlanner(W, H, FPS, sensitive_cfg)
    for k in range(3 * FPS):
        planner.update(posture_stage(k)[:2])              # 只有兩個人：一站一蹲
    assert planner.lead.standing == ()


def test_posture_ignored_when_all_stand(sensitive_cfg):
    planner = TargetPlanner(W, H, FPS, sensitive_cfg)
    run_posture(planner, 3 * FPS, side_h=400.0, side_amp=0.0)
    assert planner.lead_ids == ()


def test_posture_off_matches_original(lead_cfg):
    """lead_posture=False（預設）時，加了新欄位的設定與原本逐幀相同。"""
    a = TargetPlanner(W, H, FPS, lead_cfg)
    b = TargetPlanner(W, H, FPS, dataclasses.replace(lead_cfg, lead_posture=False, lead_stand_ratio=0.5))
    for k in range(4 * FPS):
        frame = posture_stage(k) if k < 2 * FPS else stage(k)
        ta, tb = a.update(frame), b.update(frame)
        assert np.array_equal(ta, tb) and a.lead_ids == b.lead_ids


def test_presets_load():
    for name in ("wide", "normal", "sensitive"):
        cfg = load_config(["--config", f"configs/presets/{name}.yaml"])
        assert cfg.framing.lead_enabled == (name != "wide")
        assert cfg.framing.lead_posture == (name == "sensitive")


def test_stand_ratio_validated():
    with pytest.raises(SystemExit, match="lead_stand_ratio"):
        load_config(["--set", "framing.lead_stand_ratio=1.5"])
