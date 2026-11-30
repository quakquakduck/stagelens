import numpy as np

from src.overlay import backend_label, compose_view


def test_backend_label_names_ugen300_for_hailo():
    assert backend_label("hailo (yolov8m_pose, async)") == \
        "Backend: ASUS UGen300 (Hailo-10H NPU) | yolov8m_pose, async"
    assert backend_label("hailo") == "Backend: ASUS UGen300 (Hailo-10H NPU)"


def test_backend_label_passes_other_backends_through():
    assert backend_label("rtmpose-balanced@cpu") == "Backend: rtmpose-balanced@cpu"
    assert backend_label("") == ""
    assert all(ord(c) < 128 for c in backend_label("hailo (yolov8s_pose)"))   # Hershey 字型只吃 ASCII


def _views(hud, debug):
    raw = np.full((360, 640, 3), 90, np.uint8)
    out = np.full((540, 960, 3), 90, np.uint8)
    return {v: compose_view(v, raw.copy(), out.copy(), (960, 540), [], None, None, hud, debug)
            for v in ("output", "split")}


def test_hud_only_drawn_when_debug():
    hud = [backend_label("hailo (yolov8m_pose, async)"), "FPS 60.0   latency 12 ms"]
    plain = _views(None, False)
    nodebug = _views(hud, False)
    dbg = _views(hud, True)
    assert np.array_equal(plain["output"], nodebug["output"])     # 預設 output 畫面不受影響
    assert not np.array_equal(plain["output"], dbg["output"])
    assert not np.array_equal(nodebug["split"], dbg["split"])
