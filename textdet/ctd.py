# -*- coding: utf-8 -*-
"""CTD（comic-text-detector）检测后端。

权重：`comictextdetector.pt.onnx`（dmMaze/comic-text-detector 系，
经 manga-image-translator 整理发布）。模型 = YOLOv5 文字块检测 +
UNet 文字分割 + DBNet 文字行检测，训练集含 Manga109。

与 DBNet 后端的区别只在「概率图从哪来」：
- 优先用 ONNX Runtime + DirectML 跑（AMD/NVIDIA/核显都行），
  没装 onnxruntime 或没有 DML 设备时退回 OpenCV DNN（CPU）；
  环境变量 TEXTDET_CTD_BACKEND=cv2 可强制走 CPU；
- 输入按 YOLOv5 letterbox 方式缩到正方形（保持比例、补灰边），
  输出 seg（文字分割）与 det（文字行概率）取最大，还原到原图尺寸；
- 阈值、滞后阈值、笔画吸附、差异门控等后处理仍由 merge_masks 完成。
"""

import os

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 同一个权重只加载一次
_CACHE = {}

_WEIGHT_NAMES = (
    "comictextdetector.pt.onnx",
    "comictextdetector.onnx",
    "comictextdetector.pt",
)

# 用到 CTD 时按需下载（约 95MB）：GitHub release，失败再试 hf-mirror 同名镜像
_WEIGHT_URLS = (
    "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx",
    "https://hf-mirror.com/zyddnys/manga-image-translator/resolve/beta-0.3/comictextdetector.pt.onnx",
)
_MIN_WEIGHT_BYTES = 80 * 1024 * 1024


def find_weight(root=None):
    root = root or _ROOT
    for name in _WEIGHT_NAMES:
        path = os.path.join(root, "weight_det", name)
        if os.path.exists(path):
            return path
    return None


class CTDDetector:
    """包住 cv2.dnn.Net 或 onnxruntime.InferenceSession，调用方式保持一致。"""

    kind = "ctd"

    def __init__(self, net, weight_path, input_size=1024, backend="cv2"):
        self.net = net
        self.weight_path = weight_path
        self.input_size = int(input_size)
        self.backend = backend
        if backend == "ort":
            self.input_name = net.get_inputs()[0].name
            self.output_names = [o.name for o in net.get_outputs()]
        else:
            self.output_names = net.getUnconnectedOutLayersNames()

    def eval(self):
        return self


def _load_ort_session(weight_path):
    """建 DirectML 会话；没装 onnxruntime 或没有 DML 设备时返回 None。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return None
    so = ort.SessionOptions()
    # 这模型上 ENABLE_ALL 的图优化耗时和收益不成比例，基础优化即可
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.log_severity_level = 3
    return ort.InferenceSession(
        weight_path, sess_options=so,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"device_id": 0}, {}])


def load_ctd(weight_path=None, input_size=1024):
    # 真正开始检测时才拉权重；已有文件直接复用
    from .weights import ensure_weight
    weight_path = ensure_weight(weight_path or find_weight(), _WEIGHT_URLS,
                                _MIN_WEIGHT_BYTES, "ctd", _WEIGHT_NAMES[0])
    if not weight_path.lower().endswith(".onnx"):
        raise ValueError("CTD 后端需要 comictextdetector.pt.onnx（OpenCV DNN 只能读 ONNX）")
    forced = os.environ.get("TEXTDET_CTD_BACKEND", "").strip().lower()
    key = (os.path.abspath(weight_path), int(input_size), forced)
    if key in _CACHE:
        return _CACHE[key]

    detector = None
    if forced != "cv2":
        try:
            sess = _load_ort_session(weight_path)
            if sess is not None:
                detector = CTDDetector(sess, weight_path, input_size=input_size, backend="ort")
                print("CTD 后端：ONNX Runtime DirectML（显卡）")
        except Exception as e:
            from .errors import safe_error_text
            print(f"CTD 的 DirectML 后端不可用，改用 OpenCV DNN（CPU）：{safe_error_text(e)}")
    if detector is None:
        net = cv2.dnn.readNetFromONNX(weight_path)
        detector = CTDDetector(net, weight_path, input_size=input_size, backend="cv2")
        print("CTD 后端：OpenCV DNN（CPU）")
    _CACHE[key] = detector
    return detector


def _letterbox(img, size, color=(114, 114, 114)):
    """等比缩到正方形内，四周补灰边；返回补边后的图与内容区位置。"""
    h, w = img.shape[:2]
    r = min(size / float(h), size / float(w))
    nw = max(1, int(round(w * r)))
    nh = max(1, int(round(h * r)))
    if (nw, nh) != (w, h):
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
    else:
        resized = img
    top = (size - nh) // 2
    left = (size - nw) // 2
    out = np.full((size, size, 3), color, np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, left, top, nw, nh


def predict_ctd_mask(det, img_bgr, long_side=None, scales=None):
    """返回与原图同尺寸的文字概率图（float32，0~1）。

    seg 是文字像素分割，det 是文字行概率，两者取逐像素最大值：
    seg 抓笔画、det 补整行，后续 merge_masks 的阈值与块填充照常处理。
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("空图像")
    size = int(long_side or det.input_size)
    h, w = img_bgr.shape[:2]

    canvas, left, top, nw, nh = _letterbox(img_bgr, size)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    if getattr(det, "backend", "cv2") == "ort":
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        outs = det.net.run(det.output_names, {det.input_name: x})
    else:
        blob = cv2.dnn.blobFromImage(rgb, scalefactor=1.0 / 255.0, size=(size, size))
        det.net.setInput(blob)
        outs = det.net.forward(det.output_names)
    out = dict(zip(det.output_names, outs))

    seg = out.get("seg")
    if seg is None:
        # 老版本导出顺序不固定，退而求其次：取通道数为 1 的那个
        seg = next(o for o in outs if o.ndim == 4 and o.shape[1] == 1)
    prob = seg[0, 0]

    line = out.get("det")
    if line is not None:
        line = line[0]
        # 2 通道时第 0 通道是概率图，第 1 通道是阈值图
        prob = np.maximum(prob, line[0])

    prob = prob[top:top + nh, left:left + nw]
    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob, 0.0, 1.0)
