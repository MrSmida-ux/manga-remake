# -*- coding: utf-8 -*-
"""manga-translator-ui-amd 的 default 检测器（DBNet + ResNet34）。

权重与 textdet/detector.py 的 DBNet 完全相同（detect-20241225.ckpt），
模型代码也一致；这里只复刻 mtu-amd 的预处理/后处理：
- 双边滤波 cv2.bilateralFilter(17, 80, 80)
- 长边缩放到 2048，补黑边到 256 倍数
- 单尺度推理，取 mask 分支，输出 ×2 后裁掉 padding 再还原原图
"""

import cv2
import numpy as np
import torch

from . import detector as _dbnet

_CACHE = {}


class DefaultDetector:
    kind = "default"

    def __init__(self, net, device):
        self.net = net
        self.device = device

    def eval(self):
        return self


def load_default(device=None):
    key = ("default", str(device))
    if key in _CACHE:
        return _CACHE[key]
    net = _dbnet.load_detector(device=device)
    dev = _dbnet._net_device(net)
    det = DefaultDetector(net, dev)
    _CACHE[key] = det
    return det


def _predict_once(det, img_bgr, long_side):
    h, w = img_bgr.shape[:2]
    filtered = cv2.bilateralFilter(img_bgr, 17, 80, 80)
    ratio = float(long_side) / max(h, w)
    tw, th = max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))
    proc = cv2.resize(filtered, (tw, th), interpolation=cv2.INTER_LINEAR)

    pad_h = (256 - th % 256) % 256
    pad_w = (256 - tw % 256) % 256
    canvas = np.zeros((th + pad_h, tw + pad_w, 3), dtype=np.uint8)
    canvas[:th, :tw] = proc

    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    x = torch.from_numpy(x.transpose(2, 0, 1))[None]
    if det.device is not None:
        x = x.to(det.device)
    with torch.no_grad():
        _, mask = det.net(x)
    mask = mask.detach().float().cpu().numpy()[0, 0]

    # mtu-amd：mask 是输入的 1/2，先 ×2 回补白尺寸，再裁 padding
    mask = cv2.resize(mask, (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask = mask[:th, :tw]
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(mask, 0.0, 1.0)


def predict_default_mask(det, img_bgr, long_side=2048, scales=None, threshold=None):
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("空图像")
    size = int(long_side or 2048)
    return _predict_once(det, img_bgr, size)
