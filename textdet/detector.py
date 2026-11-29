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


def hysteresis_threshold(prob, hi=0.55, lo=0.3):
    """双阈值（滞后阈值）：只保留与「高置信文字」连通的低置信像素。

    单阈值有两个毛病：调低会到处冒碎点，调高会切掉笔画浅的半边。
    这里先用 hi 找骨干，再把 lo 以上、且与骨干相连的区域并进来，
    于是「半个字」被补齐，而孤立的点点（只过 lo 不过 hi）被丢掉。
    """
    strong = (prob >= hi).astype(np.uint8)
    weak = (prob >= lo).astype(np.uint8)
    n, labels = cv2.connectedComponents(weak, connectivity=8)
    if n <= 1:
        return np.zeros(prob.shape, np.uint8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(labels[strong > 0])] = True
    keep[0] = False
    return (keep[labels]).astype(np.uint8) * 255


def _fill_holes(mask):
    """填掉笔画内部的空洞（「日」「目」这类字的空腔），让蒙版是实心块。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def _keep_text_clusters(mask, small_area=200, neighbor=45, big_area=300):
    """去掉孤立碎点：小连通域只有在附近存在「像样的文字块」时才保留。

    真实文字基本成行成块出现，而网点、排线、皮肤上的小噪点往往是孤立的，
    这一条能把它们清掉，同时不误伤紧挨着别的字的单个小字。
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= big_area]
    if not big:
        return mask
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= small_area:
            keep[i] = True
            continue
        cx, cy = cents[i]
        for j in big:
            x, y = stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP]
            w_, h_ = stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT]
            dx = max(x - cx, 0, cx - (x + w_))
            dy = max(y - cy, 0, cy - (y + h_))
            if max(dx, dy) <= neighbor:
                keep[i] = True
                break
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def snap_to_ink(mask, img_bgr, radius=2, contrast=16, connected=True):
    """在**原图分辨率**上把蒙版边缘吸附到实际笔画上。

    模型输出是半分辨率上采样回来的，细笔画边缘可能偏保守或偏松；
    这里把"紧挨蒙版、且明显比局部背景暗"的像素补进来，
    让蒙版边界贴着墨线走，既不漏笔画边缘，也不会漫到平滑的背景上。

    :param connected: True 时只保留与已有蒙版连通的补充块。
        网点、排线常常也在蒙版旁边，但它们与笔画不相连，
        不加这条约束就会在脸上、头发上留下细小红点。
    """
    if mask is None or img_bgr is None:
        return mask
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # 局部背景：大核中值滤波，避免整体亮度差异影响
    bg = cv2.medianBlur(gray, 31)
    ink = ((bg.astype(np.int16) - gray.astype(np.int16)) > contrast).astype(np.uint8) * 255
    near = cv2.dilate(mask, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)))
    merged = cv2.bitwise_or(mask, cv2.bitwise_and(ink, near))
    if connected:
        n, labels = cv2.connectedComponents((merged > 0).astype(np.uint8), connectivity=8)
        keep = np.zeros(n, dtype=bool)
        keep[np.unique(labels[mask > 0])] = True
        keep[0] = False
        merged = np.where(keep[labels], 255, 0).astype(np.uint8)
    return merged


def _fill_text_boxes(mask, max_side=220, max_area=24000, min_ratio=0.06):
    """把「小字块」的外接矩形填实。

    模型可能只认出一个字的一部分（浅墨、被网点干扰），留下半个字没盖住，
    合成后就会看到残留的原文字。真实的译文页在同样位置本来就有字，
    所以整块盖掉是安全的；这里只对够小、够「实」的块做，避免糊掉整幅画。
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    out = mask.copy()
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        if w_ > max_side or h_ > max_side:
            continue
        box = int(w_) * int(h_)
        if box > max_area or a / float(box) < min_ratio:
            continue
        out[y:y + h_, x:x + w_] = 255
    return out


def _drop_border_slivers(mask, edge=3, max_area=400):
    """去掉贴着页面边缘的细碎条块（扫描边、出血位压出来的噪点）。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    h, w = mask.shape[:2]
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        touch = x <= edge or y <= edge or x + w_ >= w - edge or y + h_ >= h - edge
        keep[i] = not (touch and a < max_area)
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _match_offset(gray_a, gray_b, max_shift=12, step=4):
    """粗到细搜索两图的最佳平移，返回 (dx, dy)。"""
    h, w = gray_a.shape
    s = 4
    a = cv2.resize(gray_a, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(gray_b, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA).astype(np.float32)
    hh, ww = a.shape

    def diff_at(dx, dy):
        m = np.float32([[1, 0, dx], [0, 1, dy]])
        sb = cv2.warpAffine(b, m, (ww, hh), borderValue=255)
        return float(np.abs(a - sb).mean())

    ms = max(1, int(round(max_shift / float(s))))
    best = (1e9, 0, 0)
    for dy in range(-ms, ms + 1, 2):
        for dx in range(-ms, ms + 1, 2):
            v = diff_at(dx, dy)
            if v < best[0]:
                best = (v, dx, dy)
    _, bx, by = best
    bx, by = bx * s, by * s
    fine = (best[0], bx, by)
    for dy in range(by - s, by + s + 1, 2):
        for dx in range(bx - s, bx + s + 1, 2):
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            sb = cv2.warpAffine(gray_b, m, (w, h), borderValue=255)
            v = float(np.abs(gray_a - sb)[20:h - 20, 20:w - 20].mean()) if h > 60 and w > 60 else 1e9
            if v < fine[0]:
                fine = (v, dx, dy)
    return int(fine[1]), int(fine[2]), float(fine[0])


def filter_unchanged_blocks(mask, img_bgr, ref_bgr, abs_thresh=12.0,
                            rel=0.55, max_global=26.0, tol=2):
    """只保留「译文页（上层图）确实改动过」的文字块。

    很多汉化版对气泡外的语气词、艺术字不做翻译，原样保留。
    这些位置盖蒙版没有意义，还会因为两版扫描差异在成品上留下补丁痕迹。
    做法：把上层图对齐到底图，逐块比较像素差异；几乎没变的块直接丢掉。
    如果两版整体差异就很大（配对错了、整页重绘），则不做筛选，保持原样。
    """
    if mask is None or img_bgr is None or ref_bgr is None:
        return mask
    if img_bgr.shape[:2] != ref_bgr.shape[:2]:
        ref_bgr = cv2.resize(ref_bgr, (img_bgr.shape[1], img_bgr.shape[0]))
    ga = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    dx, dy, gdiff = _match_offset(ga, gb)
    if gdiff > max_global:
        # 两版整体差异过大：无法可靠判断，放弃筛选
        return mask

    m = np.float32([[1, 0, dx], [0, 1, dy]])
    gb_al = cv2.warpAffine(gb, m, (ga.shape[1], ga.shape[0]), borderValue=255)
    diff = np.abs(ga - gb_al)

    # 以整页差异的中位数作基线：两版扫描/压缩不同会抬高基线，
    # 只有「明显高于基线」的块才算真的被改过。
    inner = diff[20:-20, 20:-20] if diff.shape[0] > 60 and diff.shape[1] > 60 else diff
    med = float(np.median(inner))
    if med > 18.0:
        # 两版差异整体过大（不同扫描、整页重绘），无法可靠判断，保持原样
        return mask
    thr = max(abs_thresh, med * 1.8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    h, w = mask.shape[:2]
    keep = np.zeros(n, dtype=bool)
    bests = []
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        x0, y0 = max(0, x - tol), max(0, y - tol)
        x1, y1 = min(w, x + bw + tol), min(h, y + bh + tol)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = diff[y0:y1, x0:x1]
        # 允许 ±tol 的残余错位，取最小差异
        best = float(roi.mean())
        for sy in range(-tol, tol + 1):
            for sx in range(-tol, tol + 1):
                if sx == 0 and sy == 0:
                    continue
                ys0, xs0 = y0 + sy, x0 + sx
                ys1, xs1 = ys0 + (y1 - y0), xs0 + (x1 - x0)
                if ys0 < 0 or xs0 < 0 or ys1 > h or xs1 > w:
                    continue
                v = float(diff[ys0:ys1, xs0:xs1].mean())
                if v < best:
                    best = v
        bests.append(best)
        keep[i] = best >= thr

    # 整页几乎完全一致（同一批文件、配对搞错了）时不做筛选，保持原有行为
    if bests and med < 0.5 and max(bests) < 8.0:
        return mask
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def merge_masks(unet_mask, det_prob, threshold=0.3, mode="union",
                dilate=2, min_area=60, close_ksize=3, img_bgr=None, ink_snap=True,
                strong=None, cluster_filter=True, fill_holes=True, fill_boxes=True,
                ref_bgr=None, diff_gate=True):
    """把检测概率图与原有 UNet 蒙版融合。

    :param unet_mask: uint8 0/255，和原图同尺寸（可为 None）
    :param det_prob: float32 0~1，和原图同尺寸
    :param mode: union（并集，推荐）/ detect（只用检测）/ unet（旧行为）
    :param threshold: 低阈值（弱响应），默认 0.3
    :param strong: 高阈值（骨干），默认 0.55；只有与骨干连通的弱响应才会并入
    :param dilate: 膨胀像素，盖住文字边缘的抗锯齿
    :param min_area: 小于该面积的连通域丢弃（默认 60，低于此值基本都是网点碎点）
    :param cluster_filter: 去掉孤立的零星小点（真实文字一般成行成块）
    :param fill_holes: 填掉笔画内部空洞，避免蒙版上留下针孔
    :param fill_boxes: 把小块文字的外接框填实，避免只盖住半个字
    :param ref_bgr: 上层图（译文页）；给了才能做「未改动区域」筛选
    :param diff_gate: 丢掉译文页没改动过的块（气泡外未翻译的语气词、艺术字）
    :return: uint8 0/255 蒙版
    """
    mode = (mode or "union").lower()

    # 双阈值：既不会把笔画切掉一半，也不会让弱点单独成块
    hi = strong if strong is not None else max(0.55, float(threshold))
    det = hysteresis_threshold(det_prob, hi=hi, lo=float(threshold))
    if close_ksize and close_ksize > 1:
        det = cv2.morphologyEx(det, cv2.MORPH_CLOSE, np.ones((close_ksize, close_ksize), np.uint8))
    if dilate and dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1, dilate * 2 + 1))
        det = cv2.dilate(det, k)
    if ink_snap and img_bgr is not None:
        det = snap_to_ink(det, img_bgr, connected=True)
    det = _drop_small(det, min_area)
    if cluster_filter:
        det = _keep_text_clusters(det)
    det = _drop_border_slivers(det)
    if fill_boxes:
        det = _fill_text_boxes(det)
    if fill_holes:
        det = _fill_holes(det)
    if diff_gate and ref_bgr is not None:
        det = filter_unchanged_blocks(det, img_bgr, ref_bgr)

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
                         unet_mask=None, mode="union", dilate=2, min_area=60, scales=None,
                         ink_snap=True, strong=None, cluster_filter=True, fill_holes=True,
                         ref_bgr=None, diff_gate=True):
    """便捷封装：检测 + 融合一次到位。scales 不传时用多尺度默认值。"""
    prob = predict_text_mask(net, img_bgr, long_side=long_side, device=device, scales=scales)
    return merge_masks(unet_mask, prob, threshold=threshold, mode=mode,
                       dilate=dilate, min_area=min_area,
                       img_bgr=img_bgr if ink_snap else None, ink_snap=ink_snap,
                       strong=strong, cluster_filter=cluster_filter, fill_holes=fill_holes,
                       ref_bgr=ref_bgr, diff_gate=diff_gate)
