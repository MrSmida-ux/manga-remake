# -*- coding: utf-8 -*-
"""文字检测 → 蒙版。

模型来源：manga-translator-AMD（manga-image-translator 系）的
`detect-20241225.ckpt`（DBNet + resnet34，漫画文字检测）。

与上游的区别：
1. 只取 `mask` 分支（文字像素概率），不跑 bbox 的 DB 后处理，
   因此不依赖 pyclipper / shapely。
2. 输入按 256 的整数倍补白 —— 该网络有 8 次 2 倍下采样，
   尺寸不是 256 的倍数时 U-Net 跳连会因奇数尺寸报错。
3. 输出直接还原到原图尺寸的概率图（float32, 0~1）。
"""

import glob
import os

import cv2
import numpy as np
import torch

from .dbnet_model import TextDetection

# 权重缓存：同一个 (权重路径, 设备) 只加载一次
_CACHE = {}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_weight(root=None):
    """在 weight_det/ 下找检测权重，找不到再看 weight/ 是否被误放。"""
    root = root or _ROOT
    for sub in ("weight_det", "weight"):
        for ext in ("*.ckpt", "*.pth", "*.pt"):
            hits = sorted(glob.glob(os.path.join(root, sub, ext)))
            # weight/ 里放的是 UNet 蒙版模型，名字里没有 detect 的不认
            hits = [h for h in hits if "detect" in os.path.basename(h).lower()]
            if hits:
                return hits[-1]
    return None


def load_detector(weight_path=None, device=None):
    """加载检测模型。device 可以是 torch.device / 字符串 / directml 设备。"""
    weight_path = weight_path or find_weight()
    if not weight_path or not os.path.exists(weight_path):
        raise FileNotFoundError(
            "未找到文字检测权重，请把 detect-20241225.ckpt 放到 weight_det/ 目录"
        )
    if device is None:
        device = torch.device("cpu")
    key = (os.path.abspath(weight_path), str(device))
    if key in _CACHE:
        return _CACHE[key]

    net = TextDetection()
    sd = torch.load(weight_path, map_location="cpu")
    state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd
    net.load_state_dict(state)
    net.eval()
    net.to(device)
    _CACHE[key] = net
    return net


def _resize_keep_ratio(img, long_side):
    h, w = img.shape[:2]
    scale = float(long_side) / max(h, w)
    if scale <= 0:
        scale = 1.0
    rw = max(64, int(round(w * scale)))
    rh = max(64, int(round(h * scale)))
    if (rw, rh) == (w, h):
        return img, w, h
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (rw, rh), interpolation=interp), rw, rh


def _net_device(net):
    """取模型权重所在设备（检测可能跑在显卡上，而蒙版模型在 CPU）。"""
    try:
        return next(net.parameters()).device
    except (StopIteration, AttributeError):
        return None


def predict_text_mask(net, img_bgr, long_side=None, device=None, scales=None):
    """返回与原图同尺寸的文字概率图（float32，0~1）。

    默认使用多尺度推理（1024 + 2048）取逐像素最大值：
    DBNet 对尺度敏感，同一段竖排文字在某个尺度上可能整块漏检，
    多尺度能显著降低漏检率（代价是推理时间约翻倍）。
    """
    if device is None:
        device = _net_device(net)
    if scales is None:
        scales = (long_side,) if long_side else (1024, 2048)
    elif isinstance(scales, (int, float)):
        scales = (int(scales),)

    best = None
    for ls in scales:
        cur = _predict_once(net, img_bgr, int(ls), device)
        if best is None:
            best = cur
        else:
            if cur.shape != best.shape:
                cur = cv2.resize(cur, (best.shape[1], best.shape[0]), interpolation=cv2.INTER_LINEAR)
            best = np.maximum(best, cur)
    return best


def _predict_once(net, img_bgr, long_side, device=None):
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("空图像")
    if device is None:
        device = _net_device(net)
    h, w = img_bgr.shape[:2]

    small, rw, rh = _resize_keep_ratio(img_bgr, long_side)
    # 补白到 256 的倍数（网络共 8 次 2 倍下采样）
    nw = ((rw + 255) // 256) * 256
    nh = ((rh + 255) // 256) * 256
    if (nw, nh) != (rw, rh):
        canvas = np.full((nh, nw, 3), 255, np.uint8)
        canvas[:rh, :rw] = small
    else:
        canvas = small

    x = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    x = torch.from_numpy(x.transpose(2, 0, 1))[None]
    if device is not None:
        x = x.to(device)

    with torch.no_grad():
        _db, seg = net(x)

    seg = seg.detach().float().cpu().numpy()[0, 0]
    # 注意：seg 只有输入尺寸的 1/2（conv_mask 作用在 up4 上），
    # 必须按缩放比例把补白部分裁掉，否则补白会被一起缩回去，整张蒙版会横向偏移
    sy = seg.shape[0] / float(nh)
    sx = seg.shape[1] / float(nw)
    if (nw, nh) != (rw, rh):
        seg = seg[:max(1, int(round(rh * sy))), :max(1, int(round(rw * sx)))]
    if (rw, rh) != (w, h):
        seg = cv2.resize(seg, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(seg, 0.0, 1.0)


def _drop_small(mask, min_area):
    """去掉面积过小的连通域（噪点）。"""
    if min_area <= 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def snap_to_ink(mask, img_bgr, radius=2, contrast=16):
    """在**原图分辨率**上把蒙版边缘吸附到实际笔画上。

    模型输出是半分辨率上采样回来的，细笔画边缘可能偏保守或偏松；
    这里把"紧挨蒙版、且明显比局部背景暗"的像素补进来，
    让蒙版边界贴着墨线走，既不漏笔画边缘，也不会漫到平滑的背景上。
    """
    if mask is None or img_bgr is None:
        return mask
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # 局部背景：大核中值滤波，避免整体亮度差异影响
    bg = cv2.medianBlur(gray, 31)
    ink = ((bg.astype(np.int16) - gray.astype(np.int16)) > contrast).astype(np.uint8) * 255
    near = cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    return cv2.bitwise_or(mask, cv2.bitwise_and(ink, near))


def merge_masks(unet_mask, det_prob, threshold=0.3, mode="union",
                dilate=2, min_area=16, close_ksize=3, img_bgr=None, ink_snap=True):
    """把检测概率图与原有 UNet 蒙版融合。

    :param unet_mask: uint8 0/255，和原图同尺寸（可为 None）
    :param det_prob: float32 0~1，和原图同尺寸
    :param mode: union（并集，推荐）/ detect（只用检测）/ unet（旧行为）
    :param dilate: 膨胀像素，盖住文字边缘的抗锯齿
    :param min_area: 小于该面积的连通域丢弃
    :return: uint8 0/255 蒙版
    """
    mode = (mode or "union").lower()

    det = (det_prob >= threshold).astype(np.uint8) * 255
    if ink_snap and img_bgr is not None:
        det = snap_to_ink(det, img_bgr)
    if close_ksize and close_ksize > 1:
        det = cv2.morphologyEx(det, cv2.MORPH_CLOSE, np.ones((close_ksize, close_ksize), np.uint8))
    if dilate and dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        det = cv2.dilate(det, k)
    det = _drop_small(det, min_area)

    if mode == "detect" or unet_mask is None:
        return det

    unet = unet_mask.astype(np.uint8)
    if unet.shape[:2] != det.shape[:2]:
        unet = cv2.resize(unet, (det.shape[1], det.shape[0]), interpolation=cv2.INTER_NEAREST)
    unet_bin = (unet > 127).astype(np.uint8) * 255

    if mode == "unet":
        return unet_bin
    return cv2.bitwise_or(unet_bin, det)


def text_mask_from_image(net, img_bgr, long_side=None, threshold=0.3, device=None,
                         unet_mask=None, mode="union", dilate=2, min_area=16, scales=None,
                         ink_snap=True):
    """便捷封装：检测 + 融合一次到位。scales 不传时用多尺度默认值。"""
    prob = predict_text_mask(net, img_bgr, long_side=long_side, device=device, scales=scales)
    return merge_masks(unet_mask, prob, threshold=threshold, mode=mode,
                       dilate=dilate, min_area=min_area,
                       img_bgr=img_bgr if ink_snap else None, ink_snap=ink_snap)
