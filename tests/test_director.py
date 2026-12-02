import dataclasses

import numpy as np
import pytest

from src.config import load_config
from src.framing.director import (DirectorPlan, MultiPresetPlanner, Segment, load_segments,
                                  parse_segments)
from src.framing.target import TargetPlanner

from .helpers import H, W
from .test_lead import FPS, posture_stage, stage

PRESETS = ("wide", "normal", "sensitive")


# ---------- segments 解析 ----------

def test_parse_valid_sorted():
    plan = parse_segments({"default": "normal", "transition_s": 0.25,
                           "segments": [{"start": 20, "end": 25, "preset": "wide"},
                                        {"start": 13.5, "end": 17.0, "preset": "sensitive"}]}, PRESETS)
    assert plan.default == "normal" and plan.transition_s == 0.25
    assert [s.start for s in plan.segments] == [13.5, 20.0]
    assert plan.preset_at(0) == "normal"
    assert plan.preset_at(13.5) == "sensitive"
    assert plan.preset_at(16.99) == "sensitive"
    assert plan.preset_at(17.0) == "normal"                 # [start, end)
    assert plan.preset_at(22) == "wide"


def test_parse_defaults():
    plan = parse_segments({}, PRESETS)
    assert plan == DirectorPlan("normal", 0.5, [])


def test_touching_segments_ok():
    plan = parse_segments({"segments": [{"start": 0, "end": 5, "preset": "wide"},
                                        {"start": 5, "end": 8, "preset": "sensitive"}]}, PRESETS)
    assert plan.preset_at(5) == "sensitive"


@pytest.mark.parametrize("data, match", [
    ({"segments": [{"start": 0, "end": 5, "preset": "wide"},
                   {"start": 4, "end": 8, "preset": "sensitive"}]}, "segment 1 .*overlaps segment 0"),
    ({"segments": [{"start": 5, "end": 5, "preset": "wide"}]}, "segment 0: need 0 <= start < end"),
    ({"segments": [{"start": -1, "end": 5, "preset": "wide"}]}, "segment 0: need"),
    ({"segments": [{"start": "a", "end": 5, "preset": "wide"}]}, "segment 0 start must be"),
    ({"segments": [{"start": 0, "end": 5, "preset": "zoomy"}]}, "segment 0: preset 'zoomy'"),
    ({"default": "zoomy"}, "default preset"),
    ({"transition_s": -0.1}, "transition_s must be >= 0"),
    ({"segment": []}, "unknown key"),
    ({"segments": [{"start": 0, "end": 5, "preset": "wide", "zoom": 2}]}, "segment 0: unknown keys"),
    ({"segments": {"start": 0}}, "segments must be a list"),
])
def test_parse_errors(data, match):
    with pytest.raises(ValueError, match=match):
        parse_segments(data, PRESETS)


def test_load_segments_yaml(tmp_path):
    p = tmp_path / "segments.yaml"
    p.write_text("default: normal\ntransition_s: 0.5\nsegments:\n"
                 "  - {start: 13.5, end: 17.0, preset: sensitive}\n", encoding="utf-8")
    plan = load_segments(p, PRESETS)
    assert plan.segments == [Segment(13.5, 17.0, "sensitive")]
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="top level must be a mapping"):
        load_segments(p, PRESETS)
    p.write_text("", encoding="utf-8")
    assert load_segments(p, PRESETS) == DirectorPlan("normal", 0.5, [])


# ---------- MultiPresetPlanner ----------

@pytest.fixture
def cfgs(framing_cfg):
    return {"wide": framing_cfg,
            "normal": dataclasses.replace(framing_cfg, lead_enabled=True),
            "sensitive": dataclasses.replace(framing_cfg, lead_enabled=True, lead_posture=True,
                                             lead_ratio_on=1.3)}


def test_preset_files_drive_planner():
    framing = {n: load_config(["--config", f"configs/presets/{n}.yaml"]).framing for n in PRESETS}
    mp = MultiPresetPlanner(W, H, FPS, framing, parse_segments({}, PRESETS))
    assert mp.update(posture_stage(0)) is not None


def test_missing_preset_config_rejected(cfgs):
    plan = parse_segments({"segments": [{"start": 0, "end": 1, "preset": "sensitive"}]}, PRESETS)
    with pytest.raises(ValueError, match="sensitive"):
        MultiPresetPlanner(W, H, FPS, {"normal": cfgs["normal"]}, plan)
    with pytest.raises(ValueError, match="fps"):
        MultiPresetPlanner(W, H, 0, cfgs, plan)


@pytest.mark.parametrize("name", PRESETS)
def test_single_preset_matches_target_planner(cfgs, name):
    mp = MultiPresetPlanner(W, H, FPS, {name: cfgs[name]}, DirectorPlan(name, 0.5, []))
    ref = TargetPlanner(W, H, FPS, cfgs[name])
    for k in range(5 * FPS):
        persons = stage(k) if k < 3 * FPS else posture_stage(k)
        fresh = k % 2 == 0
        a, b = mp.update(persons, fresh), ref.update(persons, fresh)
        assert (a is None) == (b is None)
        if a is not None:
            np.testing.assert_array_equal(a, b)
        assert mp.lead_ids == ref.lead_ids
        assert mp.blend == 1.0


def references(cfgs, frames):
    """各版本單獨跑時每幀的目標。"""
    out = {}
    for name in ("wide", "sensitive"):
        p = TargetPlanner(W, H, FPS, cfgs[name])
        out[name] = [p.update(posture_stage(k)) for k in range(frames)]
    return out


def test_transition_interpolates_then_reaches_new_preset(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0.5,
                           "segments": [{"start": 3.0, "end": 6.0, "preset": "sensitive"}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    n = 8 * FPS
    ref = references(cfgs, n)
    sw, tr = 3 * FPS, int(0.5 * FPS)
    assert not np.allclose(ref["wide"][sw], ref["sensitive"][sw])      # 兩版確實不同
    for k in range(n):
        out = mp.update(posture_stage(k))
        w, s = ref["wide"][k], ref["sensitive"][k]
        if k < sw:
            np.testing.assert_allclose(out, w)
            assert mp.active_preset == "wide" and mp.lead_ids == ()
        elif k < sw + tr:                                   # 轉場中：介於兩版之間
            a = (k - sw) / tr
            np.testing.assert_allclose(out, (1 - a) * w + a * s)
            assert mp.active_preset == "sensitive" and mp.blend == pytest.approx(a)
            lo, hi = np.minimum(w, s), np.maximum(w, s)
            assert np.all(out >= lo - 1e-9) and np.all(out <= hi + 1e-9)
        elif k < 6 * FPS:
            np.testing.assert_allclose(out, s)
            assert mp.blend == 1.0
        elif k >= 6 * FPS + tr:
            np.testing.assert_allclose(out, w)
            assert mp.active_preset == "wide"


def test_hard_switch_when_transition_zero(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0,
                           "segments": [{"start": 3.0, "end": 6.0, "preset": "sensitive"}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    ref = references(cfgs, 4 * FPS)
    for k in range(4 * FPS):
        out = mp.update(posture_stage(k))
        np.testing.assert_allclose(out, ref["sensitive" if k >= 3 * FPS else "wide"][k])


def test_switched_in_preset_is_already_warm(cfgs):
    """所有版本每幀都更新：中途切進 sensitive 時主角已經選好，不用再等 lead_on_s。"""
    plan = parse_segments({"default": "wide",
                           "segments": [{"start": 3.0, "end": 6.0, "preset": "sensitive"}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    for k in range(3 * FPS):
        mp.update(posture_stage(k))
        assert mp.lead_ids == ()                            # wide 不選主角
    assert mp.planners["sensitive"].lead_ids == (1,)        # 背景裡已經熱好
    mp.update(posture_stage(3 * FPS))
    assert mp.active_preset == "sensitive" and mp.lead_ids == (1,)


def test_reset(cfgs):
    plan = parse_segments({"default": "wide",
                           "segments": [{"start": 1.0, "end": 6.0, "preset": "sensitive"}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    for k in range(2 * FPS):
        mp.update(posture_stage(k))
    mp.reset()
    assert mp.active_preset == "wide" and mp.blend == 1.0 and mp.lead_ids == ()
    assert all(p.lead_ids == () for p in mp.planners.values())


# ---------- 追焦單人（follow 段落） ----------

from src.framing.director import FOLLOW_LOST_S, Follow, FollowTracker  # noqa: E402
from src.framing.target import compute_target  # noqa: E402

from .helpers import make_person  # noqa: E402


@pytest.mark.parametrize("data, match", [
    ({"segments": [{"start": 0, "end": 5, "preset": "wide", "follow": {"id": 1}}]}, "exactly one"),
    ({"segments": [{"start": 0, "end": 5}]}, "exactly one"),
    ({"segments": [{"start": 0, "end": 5, "follow": {"id": -1}}]}, "track id"),
    ({"segments": [{"start": 0, "end": 5, "follow": {"at": 6, "x": 1, "y": 1}}]}, "inside the segment"),
    ({"segments": [{"start": 0, "end": 5, "follow": {"at": 1, "x": 1}}]}, "follow needs"),
    ({"segments": [{"start": 0, "end": 5, "follow": 3}]}, "must be a mapping"),
])
def test_parse_follow_errors(data, match):
    with pytest.raises(ValueError, match=match):
        parse_segments(data, PRESETS)


def test_parse_follow_ok():
    plan = parse_segments({"segments": [{"start": 2, "end": 5, "follow": {"id": 3}},
                                        {"start": 5, "end": 9, "follow": {"at": 6, "x": 800, "y": 500}}]}, PRESETS)
    assert plan.segments[0].follow == Follow(id=3)
    assert plan.segments[1].follow == Follow(at=6.0, x=800.0, y=500.0)
    assert plan.preset_at(3) == "normal"              # 追焦段落的退回版本 = default
    assert plan.presets() == {"normal"}


def _trio(ids=(0, 1, 2), xs=(500, 960, 1420)):
    return [make_person(x, 400, 400, track_id=i) for i, x in zip(ids, xs)]


def _run(mp, frames):
    return [mp.update(f) for f in frames]


def test_follow_frames_only_that_person(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0,
                           "segments": [{"start": 0, "end": 10, "follow": {"id": 2}}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    out = _run(mp, [_trio() for _ in range(30)])[-1]
    alone = compute_target([_trio()[2]], W, H, cfgs["wide"])
    assert np.allclose(out, alone)
    assert mp.active_preset == "follow:0" and mp.lead_ids == (2,)


def test_follow_by_point_picks_box(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0,
                           "segments": [{"start": 0, "end": 10, "follow": {"at": 0.5, "x": 500, "y": 600}}]},
                          PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    _run(mp, [_trio() for _ in range(int(0.5 * FPS))])
    assert mp.active_preset == "wide"                 # at 之前還沒鎖定
    _run(mp, [_trio() for _ in range(5)])
    assert mp.active_preset == "follow:0" and mp.lead_ids == (0,)
    assert mp.follow_events()[0]["event"] == "pick"


def test_follow_point_on_empty_space_errors(cfgs):
    ft = FollowTracker(Follow(at=0.0, x=10, y=10), H, FPS, cfgs["wide"])
    with pytest.raises(ValueError, match="no performer box contains"):
        ft.update(_trio(), 0.0, True)


def test_follow_handover_to_new_id_nearby(cfgs):
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"])
    assert ft.update(_trio(), 0.0, True).track_id == 1
    swapped = _trio(ids=(0, 7, 2), xs=(500, 990, 1420))   # 追蹤器把 1 號換成 7 號、稍微移動
    assert ft.update(swapped, 0.1, True).track_id == 7
    assert ft.events[-1] == {"t": 0.1, "event": "handover", "from": 1, "to": 7, "dist_h": pytest.approx(30 / 400, abs=0.01)}


def test_follow_no_handover_to_far_or_known_person(cfgs):
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"])
    ft.update(_trio(), 0.0, True)
    far = [make_person(500, 400, 400, track_id=0), make_person(1800, 400, 400, track_id=9)]
    held = ft.update(far, 0.1, True)                      # 遠處的新人不接；舊的 0 號不接
    assert held.track_id == 1                             # 鏡頭停在最後的位置
    assert not any(e["event"] == "handover" for e in ft.events)


def test_follow_gives_up_then_falls_back_to_default(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0,
                           "segments": [{"start": 0, "end": 30, "follow": {"id": 1}}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    _run(mp, [_trio() for _ in range(10)])
    gone = [make_person(500, 400, 400, track_id=0)]
    for _ in range(int((FOLLOW_LOST_S + 0.2) * FPS)):
        mp.update(gone)
    assert mp.active_preset == "wide"
    assert mp.follow_events()[-1]["event"] == "give_up"
    out = mp.update(gone)
    assert np.allclose(out, mp._last["wide"])            # 輸出 = wide 版本的目標


def test_follow_transition_blends(cfgs):
    plan = parse_segments({"default": "wide", "transition_s": 0.5,
                           "segments": [{"start": 1.0, "end": 10, "follow": {"id": 2}}]}, PRESETS)
    mp = MultiPresetPlanner(W, H, FPS, cfgs, plan)
    outs = _run(mp, [_trio() for _ in range(int(2 * FPS))])
    k = int(1.0 * FPS)
    wide = compute_target(_trio(), W, H, cfgs["wide"])
    alone = compute_target([_trio()[2]], W, H, cfgs["wide"])
    assert np.allclose(outs[k - 1], wide)
    mid = outs[k + int(0.25 * FPS)]
    assert np.all(np.minimum(wide, alone) - 1e-6 <= mid) and np.all(mid <= np.maximum(wide, alone) + 1e-6)
    assert np.allclose(outs[-1], alone)


def test_follow_handover_uses_recent_max_height(cfgs):
    """被擋住前框縮小（只剩上半身），重新出現時恢復原本身高，仍要接得上。"""
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"])
    for k in range(10):
        ft.update(_trio(), k / FPS, True)
    shrunk = [make_person(500, 400, 400, track_id=0), make_person(960, 400, 270, track_id=1),
              make_person(1420, 400, 400, track_id=2)]
    ft.update(shrunk, 10 / FPS, True)
    back = [make_person(500, 400, 400, track_id=0), make_person(960 + 200, 400, 400, track_id=8),
            make_person(1420, 400, 400, track_id=2)]
    assert ft.update(back, 11 / FPS, True).track_id == 8


def test_follow_known_neighbour_not_taken_but_duplicate_is(cfgs):
    from src.framing.director import FOLLOW_KNOWN_S
    # 3 號一直站在 1 號旁邊（同框 > FOLLOW_KNOWN_S）：1 號消失時不能接給他
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"])
    n = int((FOLLOW_KNOWN_S + 0.3) * FPS)
    pair = lambda: [make_person(960, 400, 400, track_id=1), make_person(1060, 400, 400, track_id=3)]
    for k in range(n):
        ft.update(pair(), k / FPS, True)
    assert ft.update([make_person(1060, 400, 400, track_id=3)], n / FPS, True).track_id == 1   # 停在原地
    # 換號時新號 5 比舊號早出現 0.1 s（同框很短）：仍可接手
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"])
    for k in range(10):
        ft.update([make_person(960, 400, 400, track_id=1)], k / FPS, True)
    for k in range(10, 13):
        ft.update([make_person(960, 400, 400, track_id=1), make_person(965, 400, 400, track_id=5)], k / FPS, True)
    assert ft.update([make_person(965, 400, 400, track_id=5)], 13 / FPS, True).track_id == 5


# ---- 顏色線索接手 ------------------------------------------------------------
def _paint(frame, persons, colors):
    """在原畫面上把每個人的框塗成指定顏色（BGR）。"""
    for p, c in zip(persons, colors):
        x0, y0, x1, y1 = p.bbox.astype(int)
        frame[y0:y1, x0:x1] = c
    return frame


def _colored(persons, colors):
    return _paint(np.zeros((H, W, 3), np.uint8), persons, colors)


RED, BLUE, RED2 = (30, 30, 220), (220, 60, 30), (40, 35, 210)


def test_parse_follow_color():
    assert parse_segments({"segments": []}, PRESETS).follow_color is True
    assert parse_segments({"follow_color": False, "segments": []}, PRESETS).follow_color is False
    with pytest.raises(ValueError, match="follow_color"):
        parse_segments({"follow_color": "yes", "segments": []}, PRESETS)


def test_color_blocks_wrong_handover_then_takes_right_one(cfgs):
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"], use_color=True)
    pair = [make_person(960, 400, 400, track_id=1), make_person(1500, 400, 400, track_id=2)]
    for k in range(10):
        ft.frame = _colored(pair, [RED, BLUE])
        ft.update(pair, k / FPS, True)
    # 1 號消失；附近（位置接得上）出現穿藍色的新號 8 → 不接
    blue_new = [make_person(1000, 400, 400, track_id=8), make_person(1500, 400, 400, track_id=2)]
    ft.frame = _colored(blue_new, [BLUE, BLUE])
    assert ft.update(blue_new, 10 / FPS, True).track_id == 1
    # 穿紅色（亮度略不同）的新號 9 → 接
    red_new = [make_person(1000, 400, 400, track_id=9), make_person(1500, 400, 400, track_id=2)]
    ft.frame = _colored(red_new, [RED2, BLUE])
    assert ft.update(red_new, 11 / FPS, True).track_id == 9
    ev = ft.events[-1]
    assert ev["event"] == "handover" and ev["to"] == 9 and ev["color"] < 0.45 and "relaxed" not in ev


def test_color_prefers_matching_over_nearest(cfgs):
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"], use_color=True)
    one = [make_person(960, 400, 400, track_id=1)]
    for k in range(10):
        ft.frame = _colored(one, [RED])
        ft.update(one, k / FPS, True)
    two = [make_person(980, 400, 400, track_id=5), make_person(1080, 400, 400, track_id=6)]
    ft.frame = _colored(two, [BLUE, RED])
    assert ft.update(two, 10 / FPS, True).track_id == 6                # 較遠但顏色對


def test_color_relaxes_after_wait(cfgs):
    from src.framing.director import FOLLOW_RELAX_S
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"], use_color=True)
    one = [make_person(960, 400, 400, track_id=1)]
    for k in range(10):
        ft.frame = _colored(one, [RED])
        ft.update(one, k / FPS, True)
    blue = [make_person(1000, 400, 400, track_id=8)]                    # 例如整個舞台燈光換成藍色
    n = int((FOLLOW_RELAX_S + 0.1) * FPS)
    got = None
    for k in range(10, 10 + n + 1):
        ft.frame = _colored(blue, [BLUE])
        got = ft.update(blue, k / FPS, True)
    assert got.track_id == 8 and ft.events[-1].get("relaxed") is True


def test_color_off_is_position_only(cfgs):
    ft = FollowTracker(Follow(id=1), H, FPS, cfgs["wide"], use_color=False)
    one = [make_person(960, 400, 400, track_id=1)]
    for k in range(10):
        ft.frame = _colored(one, [RED])
        ft.update(one, k / FPS, True)
    blue = [make_person(1000, 400, 400, track_id=8)]
    ft.frame = _colored(blue, [BLUE])
    assert ft.update(blue, 10 / FPS, True).track_id == 8


def test_hist_red_wraparound():
    from src.framing.appearance import hist_dist, torso_hist
    p = make_person(960, 400, 400)
    a = torso_hist(_colored([p], [(30, 30, 220)]), p)      # 色相 ≈ 0
    b = torso_hist(_colored([p], [(40, 35, 210)]), p)      # 色相 ≈ 178
    assert hist_dist(a, b) < 0.2
