"""直式輸出（9:16）在橫式原片上：放大倍率以「全高直條」為 1x，可在 1x–zoom_max 間變化。"""
import copy

import numpy as np
import pytest

from src.framing.camera import VirtualCamera
from src.framing.target import compute_target, full_crop_w, target_to_rect
from src.utils.metrics import QualityMetrics

from .helpers import H, W, make_person

ASPECT = 9 / 16


@pytest.fixture
def vcfg(framing_cfg):
    c = copy.deepcopy(framing_cfg)
    c.aspect = ASPECT
    return c


def test_full_crop_w():
    assert full_crop_w(W, H, W / H) == pytest.approx(W)
    assert full_crop_w(W, H, ASPECT) == pytest.approx(H * ASPECT)      # 607.5
    assert full_crop_w(1080, 1920, ASPECT) == pytest.approx(1080)      # 直拍原片 → 整張


def test_vertical_zoom_varies(vcfg):
    near = compute_target([make_person(960, 150, 800)], W, H, vcfg)    # 大的人 → 接近全高
    far = compute_target([make_person(960, 500, 150)], W, H, vcfg)     # 小的人 → 放大
    cw_max = full_crop_w(W, H, ASPECT)
    assert cw_max / vcfg.zoom_max - 1e-6 <= far[2] < near[2] <= cw_max + 1e-6
    assert near[2] / far[2] > 1.5


def test_vertical_spread_group_full_height_strip_follows_centre(vcfg):
    out = compute_target([make_person(1400, 300, 300), make_person(1800, 300, 300)], W, H, vcfg)
    cw = full_crop_w(W, H, ASPECT)
    assert out[2] == pytest.approx(cw)
    x0, y0, x1, y1 = target_to_rect(out, ASPECT)
    assert y1 - y0 == pytest.approx(H, abs=1)                          # 全高（垂直位置由鏡頭夾回畫面內）
    assert x0 > W / 2                                                   # 在人群那側，不是畫面中間


def test_vertical_camera_inside_and_aspect(vcfg):
    cam = VirtualCamera(W, H, vcfg)
    rng = np.random.default_rng(0)
    cw_max = full_crop_w(W, H, ASPECT)
    for _ in range(400):
        t = np.array([rng.uniform(0, W), rng.uniform(0, H), rng.uniform(50, 2000)])
        x0, y0, x1, y1 = cam.update(t)
        assert -1e-6 <= x0 and x1 <= W + 1e-6 and -1e-6 <= y0 and y1 <= H + 1e-6
        assert (x1 - x0) / (y1 - y0) == pytest.approx(ASPECT, rel=1e-3)
        assert cw_max / vcfg.zoom_max - 1e-6 <= x1 - x0 <= cw_max + 1e-6
        assert 1 - 1e-6 <= cam.zoom <= vcfg.zoom_max + 1e-6


def test_vertical_lost_returns_to_strip_near_last_position(vcfg):
    cam = VirtualCamera(W, H, vcfg)
    for _ in range(300):
        cam.update(np.array([1500.0, 500.0, 300.0]))
    for _ in range(800):
        cam.update(None)
    cw_max = full_crop_w(W, H, ASPECT)
    assert cam.state[2] == pytest.approx(cw_max, rel=0.05)
    assert cam.state[0] > W / 2                                         # 留在右側，不跳回中間


def test_metrics_zoom_relative_to_strip(vcfg):
    m = QualityMetrics(W, H, vcfg)
    cw = full_crop_w(W, H, ASPECT)
    assert m.cw_max == pytest.approx(cw)
