"""Tests for the synthetic over-exposure helpers in scripts/eval_lighting.py."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.lighting.restore import FaceRestorer

from .test_restore import synthetic_scene

_spec = importlib.util.spec_from_file_location(
    "eval_lighting", Path(__file__).resolve().parents[1] / "scripts" / "eval_lighting.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def test_gain_one_is_identity():
    img, person, face = synthetic_scene(face_value=180)
    out = ev.overexpose(img, face.cx, face.cy, 1.5 * face.width, 1.0)
    assert np.array_equal(out, img)


def test_pixels_beyond_cutoff_unchanged():
    img, person, face = synthetic_scene(face_value=180)
    sigma = 1.5 * face.width
    out = ev.overexpose(img, face.cx, face.cy, sigma, 3.0)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    far = (xx - face.cx) ** 2 + (yy - face.cy) ** 2 > (4 * sigma) ** 2
    assert far.any()
    assert np.array_equal(out[far], img[far])
    assert (out[~far].astype(int) >= img[~far]).all()       # gain only brightens
    assert (out != img).any()


def test_restoration_reduces_luminance_error(lighting_cfg):
    img, person, face = synthetic_scene(face_value=180)
    deg = ev.overexpose(img, face.cx, face.cy, 1.5 * face.width, 3.0)
    rest = deg.copy()
    cfg = replace(lighting_cfg, strength_ema=1.0)
    person.track_id = -1
    stats = FaceRestorer(cfg).apply(rest, [person])
    assert stats and stats[0].strength > 0.5
    m = ev.face_metrics(img, deg, rest, person, cfg)
    assert m["dL_mae_rest"] < m["dL_mae_deg"]
    assert m["changed_outside_mask"] == 0
    assert m["drift_a"] < 1.0 and m["drift_b"] < 1.0
