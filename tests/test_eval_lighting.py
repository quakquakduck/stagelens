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
    assert (out[~far] != img[~far]).any()


def test_restoration_reduces_luminance_error(lighting_cfg):
    img, person, face = synthetic_scene(face_value=180)
    deg = ev.overexpose(img, face.cx, face.cy, 1.5 * face.width, 3.0)
    rest = deg.copy()
    cfg = replace(lighting_cfg, strength_ema=1.0)
    person.track_id = -1
    stats = FaceRestorer(cfg).apply(rest, [person])
    assert stats and stats[0].strength > 0.5
    m = ev.face_metrics(img, deg, rest, person, cfg)
    assert m["dL_mae_rest"] < 0.95 * m["dL_mae_deg"]
    assert m["L_psnr_rest"] > m["L_psnr_deg"]
    assert m["changed_outside_mask"] == 0
    assert m["drift_a"] < 1.0 and m["drift_b"] < 1.0


def test_srgb_linear_reference_points_and_round_trip():
    # IEC 61966-2-1 reference points
    assert np.isclose(ev.srgb_to_linear(np.array(0.04045)), 0.04045 / 12.92)
    assert np.isclose(ev.srgb_to_linear(np.array(0.5)), 0.21404, atol=1e-5)
    assert np.isclose(ev.srgb_to_linear(np.array(1.0)), 1.0)
    x = np.linspace(0, 1, 256)
    assert np.allclose(ev.linear_to_srgb(ev.srgb_to_linear(x)), x, atol=1e-6)


def test_overexpose_scales_linear_light_exactly():
    img, person, face = synthetic_scene(face_value=120)
    sigma, gain = 1.5 * face.width, 3.0
    out = ev.overexpose(img, face.cx, face.cy, sigma, gain)
    G = ev.spotlight_gain(img.shape, face.cx, face.cy, sigma, gain)
    cy, cx = int(round(face.cy)), int(round(face.cx))
    ys, xs = np.array([cy, cy + 5, cy - 40, 5]), np.array([cx, cx - 7, cx + 60, 5])
    lin = ev.srgb_to_linear(img[ys, xs].astype(np.float64) / 255) * G[ys, xs][:, None]
    expect = np.round(ev.linear_to_srgb(np.clip(lin, 0, 1)) * 255)
    assert np.abs(out[ys, xs].astype(int) - expect).max() <= 1
    assert G[cy, cx] > 2.9 and G[5, 5] == 1.0
    # a bright face at g=4 saturates: the result is clipped at 255, not wrapped around
    hot = ev.overexpose(synthetic_scene(face_value=230)[0], face.cx, face.cy, sigma, 4.0)
    assert (hot[cy, cx] == 255).all()


def test_psnr_identical_is_inf_and_summary_handles_inf_nan():
    assert ev.l_psnr(0.0) == float("inf")
    assert np.isclose(ev.l_psnr(1.0), 40.0)
    rows = [dict(L_mse_deg=0.0, L_mse_rest=0.0, L_psnr_deg=float("inf"), L_psnr_rest=float("inf"),
                 dL_mae_deg=0.0, dL_mae_rest=0.0, detail_clip1_deg=float("nan")),
            dict(L_mse_deg=4.0, L_mse_rest=1.0, L_psnr_deg=ev.l_psnr(4.0), L_psnr_rest=ev.l_psnr(1.0),
                 dL_mae_deg=2.0, dL_mae_rest=1.0, detail_clip1_deg=0.5)]
    s = ev.summarize(rows)
    assert s["L_psnr_rest"]["mean"] == 40.0 and s["L_psnr_rest"]["n_inf"] == 1
    assert np.isclose(s["L_psnr_pooled_rest"]["mean"], ev.l_psnr(0.5))
    assert s["detail_clip1_deg"]["n"] == 1
    assert s["faces_dL"] == {"better": 1, "unchanged": 1, "worse": 0}


def test_face_metrics_catches_outside_edit_and_colour_drift(lighting_cfg):
    img, person, face = synthetic_scene(face_value=180)
    rest = img.copy()
    rest[5, 5] = (255, 255, 255)                                    # far outside the face
    m = ev.face_metrics(img, img, rest, person, lighting_cfg)
    assert m["changed_outside_mask"] == 1 and m["dL_mae_rest"] == 0.0
    assert m["L_psnr_deg"] == float("inf")
    tinted = img.copy()
    tinted[..., 2] = np.clip(tinted[..., 2].astype(int) + 25, 0, 255)  # push red: a* up
    m = ev.face_metrics(img, img, tinted, person, lighting_cfg)
    assert m["drift_a"] > 3.0


def test_clip_masks_separate_single_and_all_channel_saturation(lighting_cfg):
    img, person, face = synthetic_scene(face_value=180)
    one = img.copy()
    one[..., 2] = 255                                               # only R saturated
    m = ev.face_metrics(img, one, one, person, lighting_cfg)
    assert m["clip1_px"] > 1000 and m["clip3_px"] == 0
    white = img.copy()
    white[:] = 255                                                  # all channels saturated
    m = ev.face_metrics(img, white, white, person, lighting_cfg)
    assert 0 < m["clip3_px"] <= m["clip1_px"]
    assert m["detail_clip3_deg"] == 0.0                             # no texture left at all
