"""Hailo 後端的前後處理：逐項對照 rtmlib 的實作，並用假 runner 跑完整條 HailoBackend。

不需要 UGen300、HailoRT 或模型檔。對照 rtmlib 的測試在 rtmlib 未安裝時自動略過。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.config import HailoConfig
from src.detection import hailo_postprocess as hp
from src.detection.hailo_two_stage import HailoTwoStageBackend as HailoBackend

DET_HW = (640, 640)
POSE_WH = (192, 256)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def frame(rng):
    return rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8)


def _num_anchors(hw):
    return sum((hw[0] // s) * (hw[1] // s) for s in hp.YOLOX_STRIDES)


# ---------------------------------------------------------------------------
# 對照 rtmlib
# ---------------------------------------------------------------------------

try:
    from rtmlib import RTMPose, YOLOX
except ImportError:                      # 只略過對照 rtmlib 的測試
    RTMPose = YOLOX = None
needs_rtmlib = pytest.mark.skipif(RTMPose is None, reason="rtmlib not installed")


def _fake_yolox(score_thr=0.3, nms_thr=0.5):
    return SimpleNamespace(model_input_size=DET_HW, det_mode="human", score_thr=score_thr, nms_thr=nms_thr)


def _fake_rtmpose(normalize: bool):
    mean, std = (hp.POSE_MEAN, hp.POSE_STD) if normalize else (None, None)
    return SimpleNamespace(model_input_size=POSE_WH, mean=mean, std=std)


@needs_rtmlib
def test_letterbox_matches_rtmlib(frame):
    ref, ratio = YOLOX.preprocess(_fake_yolox(), frame)
    ours, lb = hp.letterbox(frame, DET_HW)
    assert lb.ratio == pytest.approx(ratio)
    np.testing.assert_array_equal(ours, ref)


@needs_rtmlib
def test_yolox_decode_matches_rtmlib(rng):
    n = _num_anchors(DET_HW)
    raw = np.zeros((1, n, 6), np.float32)
    raw[0, :, :2] = rng.uniform(-0.5, 0.5, (n, 2))
    raw[0, :, 2:4] = rng.uniform(-1, 1.5, (n, 2))
    raw[0, :, 4:] = rng.uniform(0, 1, (n, 2)) ** 3          # 多數分數偏低，少數過門檻
    ratio = 1 / 3

    ref = YOLOX.postprocess(_fake_yolox(), raw.copy(), ratio)
    boxes, scores = hp.yolox_grid_decode(raw[0].copy(), DET_HW)
    ours, _ = hp.select_person_boxes(boxes, scores, 0, 0.3, 0.5, max_det=10**6)
    ours = hp.Letterbox(ratio).to_original(ours)

    assert len(ref) > 5
    order = lambda b: b[np.lexsort(b.T[::-1])]               # noqa: E731
    np.testing.assert_allclose(order(ours), order(ref), rtol=1e-5, atol=1e-3)


@needs_rtmlib
def test_pose_crop_matches_rtmlib(frame):
    bbox = np.array([400.5, 120.0, 610.0, 900.0])
    for normalize in (False, True):
        ref_img, ref_center, ref_scale = RTMPose.preprocess(_fake_rtmpose(normalize), frame, bbox)
        crop = hp.pose_crop(frame, bbox, POSE_WH, normalize=normalize)
        np.testing.assert_allclose(crop.image, ref_img, atol=1e-4)
        np.testing.assert_allclose(crop.center, ref_center)
        np.testing.assert_allclose(crop.scale, ref_scale)


@needs_rtmlib
def test_simcc_decode_matches_rtmlib(frame, rng):
    bbox = np.array([300.0, 200.0, 520.0, 950.0])
    crop = hp.pose_crop(frame, bbox, POSE_WH)
    sx = rng.normal(0, 0.1, (1, 17, POSE_WH[0] * 2)).astype(np.float32)
    sy = rng.normal(0, 0.1, (1, 17, POSE_WH[1] * 2)).astype(np.float32)
    sx[0, np.arange(17), rng.integers(0, sx.shape[2], 17)] = 0.9
    sy[0, np.arange(17), rng.integers(0, sy.shape[2], 17)] = 0.8

    ref_k, ref_s = RTMPose.postprocess(_fake_rtmpose(False), (sx, sy), crop.center, crop.scale)
    k, s = hp.decode_simcc(sx[0], sy[0], crop, POSE_WH)
    np.testing.assert_allclose(k, ref_k[0], rtol=1e-5, atol=1e-3)
    np.testing.assert_allclose(s, ref_s[0], rtol=1e-6)


# ---------------------------------------------------------------------------
# Hailo 輸出格式
# ---------------------------------------------------------------------------

def _levels_from_flat(flat_logits: np.ndarray, hw=DET_HW):
    """把扁平 (N,6) 拆回 Hailo 的 9 個 NHWC 輸出（名稱亂取、順序打亂）。"""
    outs, i = {}, 0
    for s in hp.YOLOX_STRIDES:
        h, w = hw[0] // s, hw[1] // s
        block = flat_logits[i:i + h * w].reshape(h, w, 6)
        i += h * w
        outs[f"yolox/conv{s}_c"] = block[..., 5:6]
        outs[f"yolox/conv{s}_a"] = block[..., 0:4][None]       # 有些輸出帶 batch 維度
        outs[f"yolox/conv{s}_b"] = block[..., 4:5]
    names = list(outs)
    np.random.default_rng(1).shuffle(names)
    return {n: outs[n] for n in names}


def test_assemble_from_hailo_levels_matches_flat(rng):
    n = _num_anchors(DET_HW)
    logits = rng.normal(0, 2, (n, 6)).astype(np.float32)
    levels = hp.group_yolox_outputs(_levels_from_flat(logits), DET_HW)
    raw = hp.assemble_yolox(levels, logits=True)

    expected = logits.copy()
    expected[:, 4:] = hp.sigmoid(expected[:, 4:])
    # 單類別時 obj / cls 都是 1 通道、無法區分，但用到的只有兩者乘積
    np.testing.assert_allclose(raw[:, :4], expected[:, :4], rtol=1e-6)
    np.testing.assert_allclose(raw[:, 4] * raw[:, 5], expected[:, 4] * expected[:, 5], rtol=1e-6)
    _, scores = hp.yolox_grid_decode(raw, DET_HW)
    _, ref_scores = hp.yolox_grid_decode(expected, DET_HW)
    np.testing.assert_allclose(scores, ref_scores, rtol=1e-6)


def test_group_yolox_multiclass_identifies_cls_by_channels(rng):
    h, w = DET_HW[0] // 32, DET_HW[1] // 32
    outs = {}
    for s in hp.YOLOX_STRIDES:
        hh, ww = DET_HW[0] // s, DET_HW[1] // s
        outs[f"cls{s}"] = np.zeros((hh, ww, 80))
        outs[f"obj{s}"] = np.zeros((hh, ww, 1))
        outs[f"reg{s}"] = np.zeros((hh, ww, 4))
    lv = hp.group_yolox_outputs(outs, DET_HW)[2]
    assert lv["cls"].shape == (h, w, 80) and lv["obj"].shape == (h, w, 1) and lv["reg"].shape == (h, w, 4)


def test_group_yolox_reports_wrong_input_size():
    outs = {f"o{i}": np.zeros((10, 10, 4 if i == 0 else 1)) for i in range(3)}
    with pytest.raises(ValueError, match="stride 8"):
        hp.group_yolox_outputs(outs, DET_HW)


def test_parse_hailo_nms_flat_and_list():
    per_class = [np.array([[0.1, 0.2, 0.5, 0.4, 0.9], [0.0, 0.0, 0.1, 0.1, 0.2]], np.float32),
                 np.zeros((0, 5), np.float32),
                 np.array([[0.3, 0.3, 0.6, 0.6, 0.7]], np.float32)]
    flat = np.concatenate([np.r_[len(c), c.ravel()] for c in per_class] + [np.zeros(20)]).astype(np.float32)
    for buf in (flat, per_class, [per_class]):
        got = hp.parse_hailo_nms(buf)
        assert len(got) >= 3
        for g, e in zip(got, per_class):
            np.testing.assert_array_equal(g, e)


def test_decode_hailo_nms_undoes_centered_letterbox():
    img = np.zeros((1080, 1920, 3), np.uint8)
    _, lb = hp.letterbox(img, DET_HW, center=True)          # 上下各補 140 px
    # 原圖 (480, 270)–(960, 810) → 模型座標 (160, 230)–(320, 410)
    det = [np.array([[230 / 640, 160 / 640, 410 / 640, 320 / 640, 0.8]], np.float32)]
    boxes, scores = hp.decode_hailo_nms(det, DET_HW, lb)
    np.testing.assert_allclose(boxes[0], [480, 270, 960, 810], atol=0.5)
    assert scores[0] == pytest.approx(0.8)


@pytest.mark.parametrize("shape", [(1, 17, 384), (17, 384), (17, 1, 384), (384, 17), (1, 1, 17, 384)])
def test_normalize_simcc_shapes(shape):
    a = np.zeros(shape, np.float32)
    assert hp.normalize_simcc(a).shape == (17, 384)


def test_split_simcc_by_length():
    x, y = np.zeros((1, 17, 384)), np.ones((17, 512))
    sx, sy = hp.split_simcc({"out_b": y, "out_a": x}, POSE_WH)
    assert sx.shape == (17, 384) and sy.shape == (17, 512) and sy.all()


# ---------------------------------------------------------------------------
# HailoBackend：用假 runner 跑完整流程
# ---------------------------------------------------------------------------

class FakeRunner:
    def __init__(self, input_shape, fn, is_nms=False):
        self._shape, self._fn, self._nms = input_shape, fn, is_nms
        self.seen = []
        self.closed = False

    @property
    def input_shape(self):
        return self._shape

    @property
    def is_nms(self):
        return self._nms

    def run(self, inputs):
        self.seen.extend(inputs)
        return [self._fn(x) for x in inputs]

    def close(self):
        self.closed = True


def _yolox_runner_with_one_person(cx, cy, w, h, stride=16):
    """在模型座標 (cx,cy) 放一個 w×h 的人，其餘 anchor 分數極低。"""
    n = _num_anchors(DET_HW)
    logits = np.full((n, 6), -10.0, np.float32)
    logits[:, :4] = 0.0
    offset = sum((DET_HW[0] // s) * (DET_HW[1] // s) for s in hp.YOLOX_STRIDES if s < stride)
    gx, gy = int(cx // stride), int(cy // stride)
    i = offset + gy * (DET_HW[1] // stride) + gx
    logits[i] = [cx / stride - gx, cy / stride - gy, np.log(w / stride), np.log(h / stride), 6.0, 6.0]
    outs = _levels_from_flat(logits)
    return FakeRunner((*DET_HW, 3), lambda x: outs)


def _pose_runner_peaks_at_center():
    """每個關鍵點都落在裁切圖中心 → 還原後應落在人物框中心。"""
    def fn(x):
        assert x.shape == (POSE_WH[1], POSE_WH[0], 3) and x.dtype == np.uint8
        sx = np.zeros((1, 17, POSE_WH[0] * 2), np.float32)
        sy = np.zeros((1, 17, POSE_WH[1] * 2), np.float32)
        sx[..., POSE_WH[0]] = 0.9                      # 中心 = 192*2/2
        sy[..., POSE_WH[1]] = 0.9
        return {"simcc_y": sy, "simcc_x": sx}
    return FakeRunner((POSE_WH[1], POSE_WH[0], 3), fn)


def test_backend_end_to_end_with_fake_runners(frame):
    # 1920x1080 → ratio 1/3，貼左上；模型座標 (320,200) 的 60×150 框 = 原圖 (870,375)–(1050,825)
    det = _yolox_runner_with_one_person(320, 200, 60, 150)
    pose = _pose_runner_peaks_at_center()
    backend = HailoBackend(HailoConfig(), det_runner=det, pose_runner=pose)

    persons = backend.infer(frame)
    assert backend.det_format == "yolox"
    assert len(persons) == 1 and len(pose.seen) == 1
    np.testing.assert_allclose(persons[0].keypoints, np.tile([960.0, 600.0], (17, 1)), atol=3.0)
    assert {"det_npu", "det_post", "pose_npu", "pose_post"} <= set(backend.last_timings)

    backend.close()
    assert det.closed and pose.closed


def test_backend_no_person_skips_pose(frame):
    empty = {k: np.full_like(v, -10.0) for k, v in _yolox_runner_with_one_person(320, 200, 60, 150)._fn(None).items()}
    det = FakeRunner((*DET_HW, 3), lambda x: empty)
    pose = _pose_runner_peaks_at_center()
    assert HailoBackend(HailoConfig(), det_runner=det, pose_runner=pose).infer(frame) == []
    assert pose.seen == []


def test_backend_auto_selects_hailo_nms(frame):
    det_out = [np.array([[230 / 640, 160 / 640, 410 / 640, 320 / 640, 0.8]], np.float32)]
    det = FakeRunner((*DET_HW, 3), lambda x: {"nms": det_out}, is_nms=True)
    cfg = HailoConfig(det_pad_center=True, det_rgb=True)
    backend = HailoBackend(cfg, det_runner=det, pose_runner=_pose_runner_peaks_at_center())
    persons = backend.infer(frame)
    assert backend.det_format == "hailo_nms"
    np.testing.assert_array_equal(det.seen[0][300, 300], hp.letterbox(frame[..., ::-1].copy(), DET_HW, True)[0][300, 300])
    np.testing.assert_allclose(persons[0].keypoints[0], [720, 540], atol=3.0)


def test_backend_without_hailort_gives_clear_error():
    import importlib.util

    if importlib.util.find_spec("hailo_platform") is not None:
        pytest.skip("hailo_platform is installed")
    with pytest.raises(RuntimeError, match="hailo_platform is not installed"):
        HailoBackend(HailoConfig())
