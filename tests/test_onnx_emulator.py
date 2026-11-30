"""截斷 YOLOX 到 head convs 再由 host 後處理，結果要與「完整 ONNX + rtmlib 後處理」相同。

用一個小型、結構與 YOLOX head 相同的合成 ONNX 測試（不需要下載模型）。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from src.config import HailoConfig  # noqa: E402
from src.detection import hailo_postprocess as hp  # noqa: E402
from src.detection.hailo_two_stage import HailoTwoStageBackend as HailoBackend  # noqa: E402
from src.detection.onnx_emulator import OnnxRunner, cut_onnx, find_yolox_head_convs  # noqa: E402

IN = 64


def _make_tiny_yolox(path, rng):
    """input (1,3,64,64) → 每個 stride 一個特徵層 → reg(4)/obj(1)/cls(1) conv → sigmoid/concat → (1,N,6)。"""
    nodes, inits, level_outs = [], [], []

    def w(name, shape, scale=0.05, bias=None):
        inits.append(numpy_helper.from_array((rng.normal(0, scale, shape)).astype(np.float32), name))
        if bias is not None:
            inits.append(numpy_helper.from_array(np.full(shape[0], bias, np.float32), name + "_b"))
            return [name, name + "_b"]
        return [name]

    for s in hp.YOLOX_STRIDES:
        nodes.append(helper.make_node("Conv", ["input", *w(f"stem{s}", (8, 3, s, s), 1.0 / (255 * s))], [f"f{s}"],
                                      strides=[s, s], kernel_shape=[s, s]))
        nodes.append(helper.make_node("Relu", [f"f{s}"], [f"r{s}"]))
        nodes.append(helper.make_node("Conv", [f"r{s}", *w(f"mid{s}", (8, 8, 1, 1), 0.3)], [f"m{s}"]))
        nodes.append(helper.make_node("Conv", [f"m{s}", *w(f"reg{s}", (4, 8, 1, 1), 0.2, 0.0)], [f"reg_out{s}"]))
        nodes.append(helper.make_node("Conv", [f"m{s}", *w(f"obj{s}", (1, 8, 1, 1), 1.0, 0.0)], [f"obj_out{s}"]))
        nodes.append(helper.make_node("Conv", [f"m{s}", *w(f"cls{s}", (1, 8, 1, 1), 1.0, 0.0)], [f"cls_out{s}"]))
        nodes.append(helper.make_node("Sigmoid", [f"obj_out{s}"], [f"obj_sig{s}"]))
        nodes.append(helper.make_node("Sigmoid", [f"cls_out{s}"], [f"cls_sig{s}"]))
        nodes.append(helper.make_node("Concat", [f"reg_out{s}", f"obj_sig{s}", f"cls_sig{s}"], [f"cat{s}"], axis=1))
        inits.append(numpy_helper.from_array(np.array([1, 6, -1], np.int64), f"shape{s}"))
        nodes.append(helper.make_node("Reshape", [f"cat{s}", f"shape{s}"], [f"flat{s}"]))
        level_outs.append(f"flat{s}")
    nodes.append(helper.make_node("Concat", level_outs, ["all"], axis=2))
    nodes.append(helper.make_node("Transpose", ["all"], ["output"], perm=[0, 2, 1]))

    graph = helper.make_graph(
        nodes, "tiny_yolox",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, IN, IN])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, None, 6])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_finds_nine_head_convs(tmp_path):
    path = _make_tiny_yolox(tmp_path / "tiny.onnx", np.random.default_rng(0))
    heads = find_yolox_head_convs(onnx.load(str(path)))
    assert sorted(heads) == sorted(f"{k}_out{s}" for s in hp.YOLOX_STRIDES for k in ("reg", "obj", "cls"))


def test_cut_model_plus_host_postprocess_equals_full_model(tmp_path):
    rtmlib = pytest.importorskip("rtmlib")
    import onnxruntime as ort

    rng = np.random.default_rng(3)
    full = _make_tiny_yolox(tmp_path / "tiny.onnx", rng)
    cut = cut_onnx(full, tmp_path / "tiny_cut.onnx", find_yolox_head_convs(onnx.load(str(full))))

    frame = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)

    # 參考：完整 ONNX + rtmlib YOLOX 前後處理
    fake = SimpleNamespace(model_input_size=(IN, IN), det_mode="human", score_thr=0.3, nms_thr=0.5)
    img, ratio = rtmlib.YOLOX.preprocess(fake, frame)
    sess = ort.InferenceSession(str(full), providers=["CPUExecutionProvider"])
    raw = sess.run(None, {"input": img.transpose(2, 0, 1)[None].astype(np.float32)})[0]
    ref = rtmlib.YOLOX.postprocess(fake, raw, ratio)

    # Hailo 路徑：截斷模型（NHWC、logits）+ host 後處理
    pose_stub = SimpleNamespace(input_shape=(256, 192, 3), is_nms=False, close=lambda: None)
    backend = HailoBackend(HailoConfig(), det_runner=OnnxRunner(cut), pose_runner=pose_stub)
    boxes, _ = backend.detect(frame)

    assert len(ref) > 0
    order = lambda b: b[np.lexsort(np.asarray(b).T[::-1])]   # noqa: E731
    np.testing.assert_allclose(order(boxes), order(ref), rtol=1e-4, atol=1e-2)
