# -*- coding: utf-8 -*-
"""Koharu Layout HighRes 的 PyTorch/SDPA 后端（ROCm 推荐）。

参照 manga-translator-ui-amd 的 koharu_layout_highres.py：
- rfdetr 1.7.0 原生模型 + safetensors 权重（不是 ONNX 导出版）；
- 显卡上用 bf16/fp16 + optimize_for_inference，速度/显存都远好于 FP32；
- ROCm 下用 sdpa_kernel 强制 flash/efficient 后端，避免自动选中 math：
  math 会把 25600 tokens 的注意力矩阵展开，24GB 卡也会 OOM；
- 只取 text / onomatopoeia 两类实例 mask，交给 detector.py 的 merge_masks。
"""

import os
import warnings

import cv2
import numpy as np

from .errors import safe_error_text
from .koharu import _letterbox_left_top
from .weights import ensure_weight

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CACHE = {}

_WEIGHT_NAMES = (
    "koharu-layout-highres.safetensors",
    "koharu_layout_highres.safetensors",
    "model.safetensors",
)
_WEIGHT_URLS = (
    "https://www.modelscope.cn/models/hgmzhn/manga-translator-ui/resolve/master/koharu-layout-highres/model.safetensors",
    "https://hf-mirror.com/mayocream/koharu-layout-highres/resolve/main/model.safetensors",
    "https://huggingface.co/mayocream/koharu-layout-highres/resolve/main/model.safetensors",
)
_MIN_WEIGHT_BYTES = 100 * 1024 * 1024

_CLASS_NAMES = ("text", "onomatopoeia", "bubble", "panel")
_INPUT_SIZE = 1920
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def find_weight(root=None):
    root = root or _ROOT
    for name in _WEIGHT_NAMES:
        path = os.path.join(root, "weight_det", name)
        if os.path.exists(path):
            return path
    return None


def ensure_koharu_torch_weight(weight_path=None, log=print):
    return ensure_weight(weight_path or find_weight(), _WEIGHT_URLS,
                         _MIN_WEIGHT_BYTES, "koharu-torch", _WEIGHT_NAMES[0], log)


class KoharuTorchDetector:
    kind = "koharu_torch"

    def __init__(self, model, forward_model, device, dtype, input_size=_INPUT_SIZE,
                 use_sdpa_guard=False):
        self.model = model
        self.forward_model = forward_model
        self.device = device
        self.dtype = dtype
        self.input_size = int(input_size)
        self.use_sdpa_guard = bool(use_sdpa_guard)

    def eval(self):
        return self


def _run_forward(det, pixel_values):
    if not det.use_sdpa_guard:
        return det.forward_model(pixel_values)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return det.forward_model(pixel_values)


def _new_session(weight_path, device, input_size):
    import torch
    from safetensors.torch import load_file
    from rfdetr import RFDETRSeg2XLarge
    from rfdetr.config import PretrainWeightsCompatibilityWarning

    torch_device = torch.device(device) if device is not None else \
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch_device.type not in ("cuda", "cpu"):
        # torch_directml 的 privateuseone 设备不支持 rfdetr，退回 CPU
        torch_device = torch.device("cpu")
    dtype = torch.bfloat16 if torch_device.type == "cuda" and torch.cuda.is_bf16_supported() \
        else (torch.float16 if torch_device.type == "cuda" else torch.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PretrainWeightsCompatibilityWarning)
        model = RFDETRSeg2XLarge(
            pretrain_weights=None,
            resolution=int(input_size),
            num_select=160,
            num_classes=len(_CLASS_NAMES),
            device=str(torch_device),
        )
    state = load_file(weight_path, device="cpu")
    incompatible = model.model.model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Koharu safetensors 不匹配：missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)}")
    model.model.class_names = list(_CLASS_NAMES)
    model.model.model.to(torch_device).eval()

    if dtype != torch.float32:
        model.optimize_for_inference(compile=False, dtype=dtype)
        forward_model = model.model.inference_model
        # 原始 FP32 权重挪回 CPU，避免显存里留两份
        model.model.model.to("cpu")
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        forward_model = model.model.model

    use_sdpa_guard = bool(getattr(torch.version, "hip", None)) and torch_device.type == "cuda"
    return KoharuTorchDetector(model, forward_model, torch_device, dtype,
                               input_size=input_size, use_sdpa_guard=use_sdpa_guard)


def load_koharu_torch(device=None, input_size=_INPUT_SIZE, weight_path=None):
    weight_path = ensure_koharu_torch_weight(weight_path)
    key = (os.path.abspath(weight_path), str(device), int(input_size))
    if key in _CACHE:
        return _CACHE[key]
    det = _new_session(weight_path, device, input_size)
    _CACHE[key] = det
    backend = "ROCm flash/efficient SDPA" if det.use_sdpa_guard else str(det.device)
    print(f"Koharu Layout 后端：PyTorch rfdetr（{backend}，dtype={det.dtype}）")
    return det


def _unpack_output(output):
    if isinstance(output, dict):
        return output["pred_boxes"], output["pred_logits"], output["pred_masks"]
    if isinstance(output, (tuple, list)) and len(output) >= 3:
        return output[0], output[1], output[2]
    raise RuntimeError(f"Koharu 输出格式不支持：{type(output)}")


def predict_koharu_torch_mask(det, img_bgr, threshold=None, long_side=None, scales=None):
    import torch
    import torch.nn.functional as F

    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("空图像")
    h, w = img_bgr.shape[:2]
    size = int(det.input_size)
    canvas, nw, nh = _letterbox_left_top(img_bgr, size)

    # 与 mtu-amd 一致：uint8 上设备后在设备端归一化，避免 CPU 端大 float32 拷贝
    x = torch.from_numpy(canvas[:, :, ::-1].copy()).to(device=det.device, non_blocking=True)
    x = x.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).div_(255.0)
    mean = torch.tensor(_MEAN, device=det.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(_STD, device=det.device, dtype=torch.float32).view(1, 3, 1, 1)
    x.sub_(mean).div_(std).to(dtype=det.dtype)

    with torch.inference_mode():
        raw = _run_forward(det, x)
        _, pred_logits, pred_masks = _unpack_output(raw)
        logits = pred_logits.float()
        # 最后一类是 __background__
        cls_logits = logits[..., :len(_CLASS_NAMES)]
        probs = torch.sigmoid(cls_logits)
        cls_id = probs.argmax(dim=-1).reshape(-1)
        cls_score = probs.max(dim=-1).values.reshape(-1)
        keep = (cls_id < 2) & (cls_score > (float(threshold) if threshold is not None else 0.25))
        idx = torch.nonzero(keep, as_tuple=False).reshape(-1)
        if idx.numel() == 0:
            return np.zeros((h, w), dtype=np.float32)
        if idx.numel() > 160:
            order = torch.argsort(cls_score[idx], descending=True)[:160]
            idx = idx[order]

        prob = np.zeros((nh, nw), dtype=np.float32)
        for q in idx.detach().cpu().tolist():
            p = torch.sigmoid(pred_masks[0, int(q)].float())
            p = F.interpolate(p[None, None], size=(size, size),
                              mode="bilinear", align_corners=False)[0, 0, :nh, :nw]
            pm = p.detach().cpu().numpy().astype(np.float32)
            np.maximum(prob, pm, out=prob)

    prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob, 0.0, 1.0).astype(np.float32)
