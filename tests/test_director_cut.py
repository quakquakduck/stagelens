"""scripts/director_cut.py 的純函式：預設版本套用、segments 範本。"""
import importlib.util
from pathlib import Path

import yaml

from src.config import load_config
from src.framing.director import parse_segments

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("director_cut", ROOT / "scripts" / "director_cut.py")
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)


def test_preset_framing_keeps_user_overrides():
    cfg = load_config(["--set", "framing.zoom_max=2.0"])
    p = dc.preset_cfgs(cfg)
    assert set(p) == set(dc.PRESETS)
    assert not p["wide"].lead_enabled
    assert p["normal"].lead_enabled and not p["normal"].lead_posture
    assert p["sensitive"].lead_posture and p["sensitive"].lead_ratio_on == 1.3
    assert all(f.zoom_max == 2.0 for f in p.values())   # 使用者的 --set 保留
    assert not cfg.framing.lead_enabled                  # base 不被改到


def _tl(norm, sens):
    rows = lambda z: [{"s": i, "n": 30, "zoom": v, "lead": 0.0} for i, v in enumerate(z)]
    return {"normal": {"per_second": rows(norm)}, "sensitive": {"per_second": rows(sens)}}


def test_template_parses_and_suggests_runs():
    text = dc.segments_template(_tl([1.1] * 8, [1.1, 2.0, 2.1, 1.2, 1.1, 2.3, 1.1, 1.1]))
    plan = parse_segments(yaml.safe_load(text), dc.PRESETS)
    assert plan.default == "normal" and plan.segments == []        # 建議都是註解，不會自動套用
    assert "{start: 1.0, end: 3.0, preset: sensitive}" in text
    assert "{start: 5.0, end: 6.0, preset: sensitive}" in text


def test_template_without_suggestions():
    text = dc.segments_template(_tl([1.5] * 4, [1.5] * 4))
    assert "建議" not in text
    assert parse_segments(yaml.safe_load(text), dc.PRESETS).segments == []


def test_timeline_markdown_marks_lead():
    tl = _tl([1.0, 2.0], [1.0, 2.5])
    tl["sensitive"]["per_second"][1]["lead"] = 0.8
    md = dc.timeline_markdown(tl, ["normal", "sensitive"])
    assert "| 1 | 2.00x | 2.50x L |" in md
