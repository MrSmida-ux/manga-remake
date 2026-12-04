# -*- coding: utf-8 -*-
"""Koharu Layout HighRes（RF-DETR Seg 2XL）检测后端。

权重：mayocream/koharu-layout-highres 的 ONNX 导出版，放到
`weight_det/koharu-layout-highres.onnx`（174MB）。原版是 safetensors，
需要 rfdetr；这里走 ONNX Runtime，与 CTD 一样优先 DirectML，回退 CPU。

模型输出：
    dets   [1, 300, 4]  归一化 cx,cy,w,h
    labels [1, 300, 5]  类别 logits：0=text 1=onomatopoeia 2=bubble 3=panel
    masks  [1, 300, 480, 480]  全图实例 mask logits（>0 为内部）

只取 text + onomatopoeia 两类的实例 mask 作为像素级概率图，
再交给 detector.py 的 merge_masks 做阈值/吸附/差异门控。
bubble / panel 是版面框，当文字盖会把整块白底贴过去，故不取。
"""

import gc
import os

import cv2
import numpy as np

from .errors import safe_error_text

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE = {}

_WEIGHT_NAMES = (
    "koharu-layout-highres.onnx",
    "koharu-layout-highres-onnx.onnx",
    "koharu_layout_highres.onnx",
)

# 权重不在仓库里：真正用到 Koharu 检测器时才从这里拉（约 174MB）。
# 国内镜像优先，失败再试 huggingface 源；下载到 .part 后再原子改名。
_WEIGHT_URLS = (
    "https://hf-mirror.com/erdeneetemp/koharu-layout-highres-onnx/resolve/main/model.onnx",
    "https://huggingface.co/erdeneetemp/koharu-layout-highres-onnx/resolve/main/model.onnx",
)
_MIN_WEIGHT_BYTES = 160 * 1024 * 1024  # 低于此值视为下载不完整

# 官方推荐的每类置信度阈值
_CLASS_THRESHOLDS = (0.25, 0.30, 0.50, 0.40)
_INPUT_SIZE = 1920
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def find_weight(root=None):
    root = root or _ROOT
    for name in _WEIGHT_NAMES:
        path = os.path.join(root, "weight_det", name)
        if os.path.exists(path):
            return path
    return None


def ensure_koharu_weight(weight_path=None, log=print):
    """用到检测器时才拉权重；已有有效文件直接返回，不重复走网络。"""
    from .weights import ensure_weight
    return ensure_weight(weight_path or find_weight(), _WEIGHT_URLS,
                         _MIN_WEIGHT_BYTES, "koharu", _WEIGHT_NAMES[0], log)


class KoharuDetector:
    kind = "koharu"

    def __init__(self, sess, weight_path, backend="ort", input_size=_INPUT_SIZE,
                 providers=None):
        self.net = sess
        self.weight_path = weight_path
        self.backend = backend
        self.input_size = int(input_size)
        self.providers = list(providers or [])
        self.cpu_fallback = False
        if backend == "ort":
            self.input_name = sess.get_inputs()[0].name
            self.output_names = [o.name for o in sess.get_outputs()]

    def eval(self):
        return self

    def _bind(self, sess):
        self.net = sess
        self.input_name = sess.get_inputs()[0].name
        self.output_names = [o.name for o in sess.get_outputs()]

    def infer(self, input_feed):
        """DirectML 推理失败（常见为 E_OUTOFMEMORY）时，一次性回退 CPU。"""
        try:
            return self.net.run(self.output_names, input_feed)
        except Exception as exc:
            reason = safe_error_text(exc)
            use_dml = self.backend == "ort" and not self.cpu_fallback \
                and any("Dml" in p for p in self.providers)
            if not use_dml:
                raise RuntimeError(f"Koharu 推理失败：{reason}") from exc
            print(f"[koharu] DirectML 推理失败（{reason}），自动改用 CPU；"
                  f"本会话后续页都走 CPU，不再重试显卡")
            old = self.net
            self.net = None
            del old
            gc.collect()
            self._bind(_new_ort_session(self.weight_path, cpu_only=True))
            self.providers = ["CPUExecutionProvider"]
            self.cpu_fallback = True
            return self.net.run(self.output_names, input_feed)


def _new_ort_session(weight_path, cpu_only=False):
    import onnxruntime as ort
    available = ort.get_available_providers()
    if cpu_only or "DmlExecutionProvider" not in available:
        providers = ["CPUExecutionProvider"]
        kwargs = {}
    else:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        kwargs = {"provider_options": [{"device_id": 0}, {}]}
    so = ort.SessionOptions()
    # 这个模型上 ENABLE_ALL 的图优化耗时和收益不成比例，基础优化即可。
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.log_severity_level = 3
    # DML 不支持 mem pattern / 并行执行；CPU arena 也会为 1920 方图预留大量内存。
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(weight_path, sess_options=so,
                                providers=providers, **kwargs)


def load_koharu(weight_path=None, input_size=_INPUT_SIZE):
    # 真正开始检测时才拉权重；已有文件直接复用，不再走网络
    weight_path = ensure_koharu_weight(weight_path)
    force_cpu = os.environ.get("KOHARU_FORCE_CPU", "") == "1"
    key = (os.path.abspath(weight_path), int(input_size), force_cpu)
    if key in _CACHE:
        return _CACHE[key]

    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError("Koharu 后端需要 onnxruntime（建议 onnxruntime-directml）")

    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if force_cpu or \
        "DmlExecutionProvider" not in available else \
        ["DmlExecutionProvider", "CPUExecutionProvider"]
    sess = _new_ort_session(weight_path, cpu_only=force_cpu)
    det = KoharuDetector(sess, weight_path, backend="ort", input_size=input_size,
                         providers=providers)
    label = "CPU" if providers[0] == "CPUExecutionProvider" else "DirectML + CPU（失败自动回退）"
    print(f"Koharu Layout 后端：ONNX Runtime（{label}）")
    _CACHE[key] = det
    return det


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _letterbox_left_top(img, size):
    """按官方说明：长边缩放到 size，贴在白色 size×size 画布左上角。"""
    h, w = img.shape[:2]
    r = min(size / float(h), size / float(w))
    nw = max(1, int(round(w * r)))
    nh = max(1, int(round(h * r)))
    if (nw, nh) != (w, h):
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(img, (nw, nh), interpolation=interp)
    else:
        resized = img
    canvas = np.full((size, size, 3), 255, np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, nw, nh


def predict_koharu_mask(det, img_bgr, long_side=None, scales=None, threshold=None):
    """返回与原图同尺寸的 text + onomatopoeia 实例概率图（float32 0~1）。

    :param threshold: 覆盖官方每类阈值的统一值；None 时用官方默认值。
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("空图像")
    h, w = img_bgr.shape[:2]
    size = int(getattr(det, "input_size", _INPUT_SIZE))
    canvas, nw, nh = _letterbox_left_top(img_bgr, size)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - _MEAN) / _STD
    x = rgb.transpose(2, 0, 1)[None].astype(np.float32)
    feed = {det.input_name: x}
    if hasattr(det, "infer"):
        outs = det.infer(feed)
    else:  # 兼容缓存的旧 detector 对象
        outs = det.net.run(det.output_names, feed)
    out = dict(zip(det.output_names, outs))

    labels = out.get("labels")
    masks = out.get("masks")
    if labels is None or masks is None:
        # 兼容导出时改过输出名的情况：按形状认
        labels = next((o for o in outs if o.ndim == 3 and o.shape[-1] >= 4), None)
        masks = next((o for o in outs if o.ndim == 4 and o.shape[-1] >= 100), None)
    if labels is None or masks is None:
        raise RuntimeError("Koharu ONNX 输出里找不到 labels / masks")

    labels = labels[0]                       # [300, 5]
    cls_logits = labels[:, :4]
    cls_prob = _sigmoid(cls_logits)
    cls_id = np.argmax(cls_prob, axis=1)
    cls_score = cls_prob[np.arange(len(cls_id)), cls_id]
    # 只保留 text(0) / onomatopoeia(1)
    keep_cls = cls_id < 2
    if threshold is None:
        thr = np.array([_CLASS_THRESHOLDS[i] for i in cls_id], dtype=np.float32)
    else:
        thr = np.full(len(cls_id), float(threshold), dtype=np.float32)
    keep = keep_cls & (cls_score > thr)
    idx = np.where(keep)[0]
    if idx.size == 0:
        return np.zeros((h, w), dtype=np.float32)
    if idx.size > 160:
        idx = idx[np.argsort(cls_score[idx])[-160:]]

    mask_logits = masks[0]                   # [300, 480, 480]
    mh, mw = mask_logits.shape[-2:]
    prob = np.zeros((size, size), dtype=np.float32)
    for i in idx:
        # 类别置信度只用来筛实例（上面的 thr），不再压像素值：
        # merge_masks 的 0.3/0.55 双阈值是按「笔画内部≈1」设计的，
        # 乘上 0.7 左右的分类分数会把笔画整体压到阈值以下导致漏字。
        p = _sigmoid(mask_logits[i].astype(np.float32))
        np.maximum(prob, cv2.resize(p, (size, size), interpolation=cv2.INTER_LINEAR), out=prob)

    prob = prob[:nh, :nw]                    # 去掉 letterbox 白边
    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)
