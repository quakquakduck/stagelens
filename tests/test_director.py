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
