"""用 ONNX Runtime 模擬 UGen300 的輸入輸出，讓沒有 Hailo 硬體的電腦也能驗證 HailoBackend。

模擬方式與 DFC 編譯後的 HEF 一致：
- YOLOX：把模型截斷在 9 個 head conv（DFC 的 end nodes），輸出轉成 NHWC、尚未過 sigmoid；
  NMS 等後處理全交給 host（hailo_postprocess.decode_yolox）。
- RTMPose：輸入為 uint8 NHWC，正規化視為已寫進 HEF（由這裡代做）；輸出 simcc_x / simcc_y。

find_yolox_head_convs / cut_onnx 也給 scripts/prepare_hailo_onnx.py 用，產出 DFC 要 parse 的截斷版 ONNX。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .hailo_postprocess import POSE_MEAN, POSE_STD


def _require_onnx():
    try:
        import onnx
    except ImportError as e:
        raise RuntimeError("this tool needs the onnx package: pip install onnx") from e
    return onnx


def find_yolox_head_convs(model) -> list[str]:
    """找出 YOLOX 的 head conv：下游再也沒有任何 Conv 的 Conv 節點（每個尺度 reg / obj / cls 各一）。

    回傳這些節點的輸出 tensor 名稱，依 (空間大小由大到小, 通道數) 排序。
    """
    from onnx import shape_inference

    graph = shape_inference.infer_shapes(model).graph
    consumers: dict[str, list] = {}
    for node in graph.node:
        for i in node.input:
            consumers.setdefault(i, []).append(node)

    memo: dict[str, bool] = {}

    def reaches_conv(tensor: str, depth: int = 0) -> bool:
        if tensor in memo:
            return memo[tensor]
        memo[tensor] = False                       # 防止循環
        hit = False
        for n in consumers.get(tensor, []):
            if n.op_type == "Conv" or any(reaches_conv(o, depth + 1) for o in n.output):
                hit = True
                break
        memo[tensor] = hit
        return hit

    heads = [n.output[0] for n in graph.node if n.op_type == "Conv" and not reaches_conv(n.output[0])]

    shapes = {}
    for vi in list(graph.value_info) + list(graph.output):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims
    def key(name):
        d = shapes.get(name, [0, 0, 0, 0])
        return (-(d[2] if len(d) > 2 else 0), d[1] if len(d) > 1 else 0)
    return sorted(heads, key=key)


def cut_onnx(src: str | Path, dst: str | Path, outputs: Sequence[str]) -> Path:
    """把 ONNX 截斷在指定輸出（保留原輸入），存到 dst。"""
    onnx = _require_onnx()
    model = onnx.load(str(src))
    inputs = [i.name for i in model.graph.input
              if i.name not in {init.name for init in model.graph.initializer}]
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.utils.extract_model(str(src), str(dst), inputs, list(outputs))
    cut = onnx.load(str(dst))
    if any(not n.name for n in cut.graph.node):       # DFC 以節點名稱指定 end nodes，不能是空的
        for i, n in enumerate(cut.graph.node):
            n.name = n.name or f"{n.op_type}_{i}"
        onnx.save(cut, str(dst))
    return dst


def end_node_names(onnx_path: str | Path) -> list[str]:
    """產生模型輸出的節點名稱（DFC translate_onnx_model 的 end_node_names）。"""
    onnx = _require_onnx()
    model = onnx.load(str(onnx_path))
    outs = {o.name for o in model.graph.output}
    return [n.name for n in model.graph.node if any(o in outs for o in n.output)]


class OnnxRunner:
    """實作 hailo_backend.Runner 介面：輸入 NHWC uint8，輸出 NHWC（不含 batch 維度）。"""

    def __init__(self, onnx_path: str | Path, *, normalize: bool = False, nhwc_outputs: bool = True):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        _, c, h, w = inp.shape
        self._shape = (int(h), int(w), int(c))
        self._input_name = inp.name
        self._output_names = [o.name for o in self.sess.get_outputs()]
        self.normalize = normalize
        self.nhwc_outputs = nhwc_outputs

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def is_nms(self) -> bool:
        return False

    def run(self, inputs: Sequence[np.ndarray]) -> list[dict[str, np.ndarray]]:
        results = []
        for x in inputs:
            x = np.asarray(x, dtype=np.float32)
            if self.normalize:                       # 模擬 HEF 內的 normalization layer
                x = (x - np.array(POSE_MEAN, np.float32)) / np.array(POSE_STD, np.float32)
            outs = self.sess.run(None, {self._input_name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})
            d = {}
            for name, o in zip(self._output_names, outs):
                o = o[0]
                if self.nhwc_outputs and o.ndim == 3:   # (C,H,W) → (H,W,C)，與 Hailo 相同
                    o = o.transpose(1, 2, 0)
                d[name] = o
            results.append(d)
        return results

    def close(self) -> None:
        pass


def emulated_backend(det_onnx: str | Path, pose_onnx: str | Path, cut_dir: str | Path, cfg=None):
    """建立一個以 ONNX 模擬 UGen300 的 HailoBackend；YOLOX 會先截斷到 head convs（存到 cut_dir）。"""
    from .hailo_two_stage import HailoTwoStageBackend

    onnx = _require_onnx()
    heads = find_yolox_head_convs(onnx.load(str(det_onnx)))
    if len(heads) != 9:
        raise RuntimeError(f"expected 9 YOLOX head convs, found {len(heads)}: {heads}")
    cut = cut_onnx(det_onnx, Path(cut_dir) / (Path(det_onnx).stem + "_hailo_cut.onnx"), heads)
    det = OnnxRunner(cut)
    pose = OnnxRunner(pose_onnx, normalize=True, nhwc_outputs=False)
    return HailoTwoStageBackend(cfg, det_runner=det, pose_runner=pose), heads
