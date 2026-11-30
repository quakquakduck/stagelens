"""Hailo 後端：後處理（反量化、DFL 解碼、letterbox 座標還原）用假的輸出 tensor 測，不需要 UGen300。
有裝置和 HEF 時另外跑一次真實推論。"""
from __future__ import annotations

import numpy as np
import pytest

from src.config import Config
from src.detection.hailo_backend import N_KPTS, REG_MAX, STRIDES, YoloPoseDecoder, letterbox

IN_HW = (640, 640)


def _fake_outputs(person_at: tuple[int, int, int], kpt_offset: tuple[float, float]) -> dict[str, np.ndarray]:
    """產生全為「無偵測」的 9 個輸出，只在 (stride, gy, gx) 放一個高分 anchor。"""
    outs = {}
    for s in STRIDES:
        gh, gw = IN_HW[0] // s, IN_HW[1] // s
        box = np.zeros((gh, gw, 4 * REG_MAX), np.float32)
        score = np.zeros((gh, gw, 1), np.float32)
        kpt = np.zeros((gh, gw, N_KPTS * 3), np.float32)
        if s == person_at[0]:
            _, gy, gx = person_at
            d = np.full((4, REG_MAX), -10.0, np.float32)
            d[:, 4] = 10.0                                 # 四邊距離都是 4 個 stride
            box[gy, gx] = d.ravel()
            score[gy, gx] = 0.9
            k = kpt[gy, gx].reshape(N_KPTS, 3)
            k[:, 0], k[:, 1], k[:, 2] = kpt_offset[0], kpt_offset[1], 5.0
        outs[f"s{s}_box"], outs[f"s{s}_score"], outs[f"s{s}_kpt"] = box, score, kpt
    return outs


def test_decode_single_anchor():
    s, gy, gx = 16, 10, 20
    dec = YoloPoseDecoder(IN_HW, score_thr=0.4)
    boxes, scores, kxy, kconf = dec.decode(_fake_outputs((s, gy, gx), (0.25, 0.25)))
    assert boxes.shape == (1, 4) and kxy.shape == (1, N_KPTS, 2)
    cx, cy = (gx + 0.5) * s, (gy + 0.5) * s
    np.testing.assert_allclose(boxes[0], [cx - 4 * s, cy - 4 * s, cx + 4 * s, cy + 4 * s], atol=1e-2)
    # yolov8-pose：xy = raw*2*stride + grid*stride；raw=0.25 → 半個 stride
    np.testing.assert_allclose(kxy[0, 0], [gx * s + 0.5 * s, gy * s + 0.5 * s], atol=1e-3)
    assert scores[0] == pytest.approx(0.9)
    assert np.all(kconf > 0.99)


def test_decode_nothing_above_threshold():
    dec = YoloPoseDecoder(IN_HW, score_thr=0.95)
    boxes, scores, kxy, kconf = dec.decode(_fake_outputs((8, 3, 3), (0.0, 0.0)))
    assert len(boxes) == len(scores) == len(kxy) == len(kconf) == 0


def test_quantized_outputs_match_float():
    """UINT8/UINT16 輸出 + (scale, zp) 反量化後要跟浮點版本一致。"""
    outs = _fake_outputs((32, 5, 7), (0.1, -0.2))
    quant, q_outs = {}, {}
    for name, a in outs.items():
        if a.shape[-1] == 1:
            sc, zp, dt = 1 / 255, 0.0, np.uint8
        elif a.shape[-1] == 4 * REG_MAX:
            sc, zp, dt = 0.1, 128.0, np.uint8
        else:
            sc, zp, dt = 0.001, 20000.0, np.uint16
        quant[a.shape] = (sc, zp)
        q_outs[name] = np.clip(np.round(a / sc + zp), 0, np.iinfo(dt).max).astype(dt)
    ref = YoloPoseDecoder(IN_HW).decode(outs)
    got = YoloPoseDecoder(IN_HW, quant=quant).decode(q_outs)
    for r, g in zip(ref, got):
        np.testing.assert_allclose(g, r, atol=0.6)          # 量化誤差在半個像素內


def test_letterbox_roundtrip():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    img, scale, (px, py) = letterbox(frame, IN_HW)
    assert img.shape == (640, 640, 3)
    assert scale == pytest.approx(640 / 1920) and px == 0 and py == (640 - 360) // 2
    pt_in_model = np.array([320.0, 320.0])
    back = (pt_in_model - [px, py]) / scale
    np.testing.assert_allclose(back, [960, 540], atol=2)


def _device_ready() -> bool:
    try:
        from hailo_platform import Device
        return bool(Device.scan()) and Config().hailo and (Config().hef_path).is_file()
    except Exception:
        return False


@pytest.mark.skipif(not _device_ready(), reason="needs UGen300 + HailoRT + models/hailo10h HEF")
def test_hailo_device_inference():
    from src.detection.hailo_backend import HailoBackend

    cfg = Config()
    backend = HailoBackend(cfg.hef_path)
    try:
        persons = backend.infer(np.full((1080, 1920, 3), 40, np.uint8))
        assert persons == []                                  # 空白畫面不應有人
    finally:
        backend.close()


@pytest.mark.skipif(not _device_ready(), reason="needs UGen300 + HailoRT + models/hailo10h HEF")
def test_hailo_async_returns_previous_frame():
    """async 模式：第一次回傳當幀結果，之後每次回傳上一次送進去那幀的結果。"""
    from src.detection.hailo_backend import HailoBackend

    import cv2

    from src.config import REPO_ROOT

    clip = REPO_ROOT / "samples" / "clip_A_1m54.mp4"
    if not clip.is_file():
        pytest.skip("needs samples/clip_A_1m54.mp4 (real frames with dancers)")
    cap = cv2.VideoCapture(str(clip))
    frames = []
    for i in range(4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * 200)
        frames.append(cap.read()[1])
    cap.release()
    cfg = Config()
    sync_b = HailoBackend(cfg.hef_path, score_thr=0.01, async_infer=False)
    try:
        ref = []
        for f in frames:
            sync_b.infer(f)
            ref.append(sync_b.decoder.decode(sync_b._slots[0].outputs))
    finally:
        sync_b.close()
    async_b = HailoBackend(cfg.hef_path, score_thr=0.01, async_infer=True)
    try:
        got = []
        for f in frames:
            async_b.infer(f)
            last = async_b._slots[(async_b._next) % 2]          # 剛被 collect 的那組（下一個要用的就是它）
            got.append(async_b.decoder.decode(last.outputs))
    finally:
        async_b.close()
    for i, g in enumerate(got):
        r = ref[max(i - 1, 0)]
        assert len(r[0]) > 0
        np.testing.assert_allclose(g[0], r[0])
        np.testing.assert_allclose(g[2], r[2])
