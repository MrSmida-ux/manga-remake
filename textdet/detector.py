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

# 用到 DBNet 时按需下载（约 308MB）：国内 ModelScope 优先，失败再试 GitHub release
_WEIGHT_URLS = (
    "https://www.modelscope.cn/models/hgmzhn/manga-translator-ui/resolve/master/detect-20241225.ckpt",
    "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/detect-20241225.ckpt",
)
_MIN_WEIGHT_BYTES = 280 * 1024 * 1024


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
    # 真正开始检测时才拉权重；已有文件直接复用，不再走网络
    from .weights import ensure_weight
    weight_path = ensure_weight(weight_path or find_weight(), _WEIGHT_URLS,
                                _MIN_WEIGHT_BYTES, "dbnet", "detect-20241225.ckpt")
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


def predict_text_mask(net, img_bgr, long_side=None, device=None, scales=None, threshold=None):
    """返回与原图同尺寸的文字概率图（float32，0~1）。

    默认使用多尺度推理（1024 + 2048）取逐像素最大值：
    DBNet 对尺度敏感，同一段竖排文字在某个尺度上可能整块漏检，
    多尺度能显著降低漏检率（代价是推理时间约翻倍）。
    """
    if getattr(net, "kind", "dbnet") == "default":
        from .default_detector import predict_default_mask
        return predict_default_mask(net, img_bgr, long_side=long_side,
                                    scales=scales, threshold=threshold)
    if getattr(net, "kind", "dbnet") == "ctd":
        from .ctd import predict_ctd_mask
        return predict_ctd_mask(net, img_bgr, long_side=long_side, scales=scales)
    if getattr(net, "kind", "dbnet") == "koharu":
        from .koharu import predict_koharu_mask
        return predict_koharu_mask(net, img_bgr, long_side=long_side,
                                   scales=scales, threshold=threshold)
    if getattr(net, "kind", "dbnet") == "koharu_torch":
        from .koharu_torch import predict_koharu_torch_mask
        return predict_koharu_torch_mask(net, img_bgr, long_side=long_side,
                                         scales=scales, threshold=threshold)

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


def _drop_no_ink(mask, img_bgr, min_frac=0.02, max_std=18.0, min_area=150):
    """去掉蒙版里「原图这块根本没有墨线」的块。

    黑头发、纯黑网点、暗部阴影上，自适应二值化挑不出任何笔画（墨线占比 0），
    说明这里压根没有字，蒙版只是把一块画糊掉。真正的文字块哪怕字很淡，
    也总会有笔画；黑底白字的气泡四周同样会挑出墨线，不会被误删。
    """
    if mask is None or img_bgr is None:
        return mask
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ink = _ink_map(gray) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    changed = False
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        if a < min_area:
            continue
        sub = gray[y:y + h_, x:x + w_]
        if float(sub.std()) > max_std:
            continue
        if float(ink[y:y + h_, x:x + w_].mean()) >= min_frac:
            continue
        keep[i] = False
        changed = True
    if not changed:
        return mask
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _drop_unreadable(mask, img_bgr, ref_height=1440.0, ink_frac=0.004,
                     tiny_ink=0.02, min_screen=9.0):
    """去掉「根本看不清、也不可能是字」的碎块。

    两类，都很保守：

    1. 块里挑不出任何笔画。全图自适应二值化在这块内一个墨点都没有，
       说明这里是平滑的暗部/高光（黑头发、网点渐变），没有字迹。
       真正有字的地方，哪怕白底浅灰字，笔画与背景的差也远大于阈值 12。
    2. 按「整页全屏显示」缩放后最长边不到 min_screen 像素，且笔画占比也极低。
       27 寸 1440p 屏看整页约缩放 0.6~0.7，这种块在屏幕上只有几个像素，
       是网点/高光的疙瘩，不是可读的字。

    只在文档说明里出现的那点误检上动手，不影响成块的文字。
    """
    if mask is None or img_bgr is None:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ink = _ink_map(gray) > 0
    scale = float(ref_height) / float(mask.shape[0])
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    total = 0.0
    lost = 0.0
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        total += a
        sub = labels[y:y + h_, x:x + w_] == i
        frac = float(ink[y:y + h_, x:x + w_][sub].mean()) if sub.any() else 1.0
        if frac < ink_frac:
            keep[i] = False
            lost += a
            continue
        if frac < tiny_ink and max(w_, h_) * scale < min_screen:
            keep[i] = False
            lost += a
    # 一页里要丢的蒙版太多，说明这页整体挑不出笔画（全黑跨页、网点底），
    # 判断不可靠，宁可不筛
    if total > 0 and lost / total > 0.3:
        return mask
    if not lost:
        return mask
    if os.environ.get("TEXTD_DEBUG"):
        print("  [speck] 丢弃 %d/%d 块，面积占蒙版 %.1f%%"
              % (int((~keep[1:]).sum()), n - 1, lost / total * 100))
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _drop_unbacked_unet(unet_bin, det, det_prob, near=6, min_prob=0.02,
                        min_area=200, max_drop=0.5):
    """去掉老 UNet 蒙版里「检测器完全没响应」的成片块。

    UNet 是项目原有的蒙版模型，偶尔会把大片网点/皮肤阴影当成文字，
    糊出一整块（用户看到的就是脸上、手臂上莫名其妙的一坨）。
    DBNet 在这些位置的概率是 0.000，而真实文字块内一定能看到响应，
    所以「UNet 有、检测器整块没有」的大块基本可以确定是误检。

    只对大块（>= min_area）动手，小块留着无所谓；如果被判掉的块太多，
    说明检测器这一页整体失灵，那就不筛，保持原样。
    """
    if unet_bin is None or det is None or det_prob is None:
        return unet_bin
    n, labels, stats, _ = cv2.connectedComponentsWithStats(unet_bin, connectivity=8)
    if n <= 1:
        return unet_bin
    near_det = cv2.dilate(det, np.ones((near * 2 + 1, near * 2 + 1), np.uint8)) > 0
    keep = np.ones(n, dtype=bool)
    keep[0] = False
    big = 0
    dropped = 0
    for i in range(1, n):
        x, y, w_, h_, a = stats[i]
        if a < min_area:
            continue
        big += 1
        comp = labels[y:y + h_, x:x + w_] == i
        if np.any(near_det[y:y + h_, x:x + w_][comp]):
            continue
        if float(det_prob[y:y + h_, x:x + w_][comp].max()) < min_prob:
            keep[i] = False
            dropped += 1
    if big and dropped / float(big) > max_drop:
        return unet_bin
    if not dropped:
        return unet_bin
    return np.where(keep[labels], 255, 0).astype(np.uint8)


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


def _ink_map(gray):
    """自适应二值化取墨线：只看「哪里有笔画」，不受整体黑度/亮度影响。"""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    t = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY_INV, 25, 12)
    # 2x2 开运算去掉网点摩尔纹压出来的孤立小点
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return t


def _stroke_radius(ink):
    """笔画半宽（墨线内部到背景的中位距离），用来把倒角距离归一化。"""
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    vals = dt[ink > 0]
    return float(np.median(vals)) if vals.size else 1.0


def filter_unchanged_blocks(mask, img_bgr, ref_bgr, ratio=0.11, search=2,
                            min_ink=80, ink_lo=0.5, ink_hi=2.0, max_drop=0.85):
    """只保留「译文页（上层图）确实改过」的文字块。

    很多汉化版对气泡外的语气词、艺术字不翻译，原样保留；这些位置盖蒙版
    没有意义，还会把低画质的旧图贴到新图上，留下补丁痕。

    为什么不比像素亮度：两版是同一页不同年份的扫描，黑度、网纹、压缩都不同，
    整页到处都有几十级灰度的差，局部平均差根本分不开「字换了」和「扫描脏了」。

    改比字形：两边各自自适应二值化成墨线，统计「这块里有多少墨点的 1 像素内
    找不到对应的墨点」（错配比例）。
      · 字没被改 → 笔画完全重合，错配比例 0~7%；
      · 被翻译替换 → 笔画位置整体错开，错配比例 15~35%。
    这个量只跟字形位置有关，跟整体黑度、网点、压缩噪声无关，所以旧图再脏也能判。

    注意不能用「平均距离」：留有原文的拟声词笔画粗、气泡边框长，平均会被大量
    贴合良好的边线拉低，反而把「换了字的气泡」判成没改，那就漏翻了。

    :param ratio: 错配比例阈值，小于它判为「没改过」
    :param search: 允许 ±search 像素的残余错位
    :param min_ink: 墨点太少（很短的符号）判不准，一律保留
    :param ink_lo/ink_hi: 两版墨量比超出这个范围视为可疑，保留
    :param max_drop: 若超过这个比例的块都判为「没改」，多半是配对错了，不筛
    """
    if mask is None or img_bgr is None or ref_bgr is None:
        return mask
    h, w = mask.shape[:2]
    if ref_bgr.shape[:2] != (h, w):
        ref_bgr = cv2.resize(ref_bgr, (w, h), interpolation=cv2.INTER_AREA)

    ga = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    ia, ib = _ink_map(ga), _ink_map(gb)
    if ia.sum() < 1000 or ib.sum() < 1000:
        return mask

    # 整页残余平移：在墨线图上找，比在灰度图上找更稳
    dx, dy, _ = _match_offset(cv2.GaussianBlur(ia.astype(np.float32), (3, 3), 0),
                              cv2.GaussianBlur(ib.astype(np.float32), (3, 3), 0),
                              max_shift=16)
    if dx or dy:
        ib = cv2.warpAffine(ib, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                            flags=cv2.INTER_NEAREST, borderValue=0)

    radius = max(0.6, (_stroke_radius(ia) + _stroke_radius(ib)) / 2.0)
    tol = max(1.0, round(radius * 0.7, 1))  # 「算作贴合」的距离，随笔画粗细缩放
    dta = cv2.distanceTransform((ia == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dtb = cv2.distanceTransform((ib == 0).astype(np.uint8), cv2.DIST_L2, 3)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask

    keep = np.ones(n, dtype=bool)
    keep[0] = False  # 0 号是背景
    judged = 0
    dropped = 0
    for i in range(1, n):
        x, y, bw, bh, _ = stats[i]
        x1, y1 = min(w, x + bw), min(h, y + bh)
        bw, bh = x1 - x, y1 - y
        if bw < 6 or bh < 6:
            continue
        sub_a = ia[y:y1, x:x1] > 0
        na = int(sub_a.sum())
        nb = int((ib[y:y1, x:x1] > 0).sum())
        if na < min_ink or nb < min_ink:
            continue
        dens = nb / float(na)
        if dens < ink_lo or dens > ink_hi:
            continue
        judged += 1
        best = 1.0
        for sy in range(-search, search + 1):
            for sx in range(-search, search + 1):
                ys, xs = y + sy, x + sx
                if ys < 0 or xs < 0 or ys + bh > h or xs + bw > w:
                    continue
                m = ib[ys:ys + bh, xs:xs + bw] > 0
                if m.sum() < min_ink:
                    continue
                # 双向：本版有多少墨点在另一版找不到对应，取大的（宁严勿松）
                da = float((dta[y:y1, x:x1][m] > tol).mean())
                db = float((dtb[ys:ys + bh, xs:xs + bw][sub_a] > tol).mean())
                v = max(da, db)
                if v < best:
                    best = v
        if best < ratio:
            keep[i] = False
            dropped += 1

    # 绝大多数块都「没改」：不像同一页，或整页未翻译，宁可全留
    if os.environ.get("TEXTD_DEBUG"):
        print("  [diff_gate] 判定了 %d 块，判为未改动 %d 块，tol=%.1f ratio=%.2f"
              % (judged, dropped, tol, ratio))
    if judged and dropped / float(judged) > max_drop:
        return mask
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def merge_masks(unet_mask, det_prob, threshold=0.3, mode="union",
                dilate=2, min_area=60, close_ksize=3, img_bgr=None, ink_snap=True,
                strong=None, cluster_filter=True, fill_holes=True, fill_boxes=True,
                ref_bgr=None, diff_gate=True, speck_filter=True):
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
    :param speck_filter: 丢掉「挑不出笔画、或全屏看只有几像素」的碎块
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
    if speck_filter:
        det = _drop_unreadable(det, img_bgr)

    if mode == "detect" or unet_mask is None:
        return det

    unet = unet_mask.astype(np.uint8)
    if unet.shape[:2] != det.shape[:2]:
        unet = cv2.resize(unet, (det.shape[1], det.shape[0]), interpolation=cv2.INTER_NEAREST)
    unet_bin = (unet > 127).astype(np.uint8) * 255

    if mode == "unet":
        return unet_bin
    unet_bin = _drop_unbacked_unet(unet_bin, det, det_prob)
    merged = cv2.bitwise_or(unet_bin, det)
    merged = _drop_no_ink(merged, img_bgr)
    if diff_gate and ref_bgr is not None:
        # UNet 的块并进来之后再筛一次：脸上/手臂上那种成片误检，
        # 两版都一样、字根本没换，留着只会把旧图糊到新图上
        merged = filter_unchanged_blocks(merged, img_bgr, ref_bgr)
    if speck_filter:
        merged = _drop_unreadable(merged, img_bgr)
    return merged


def text_mask_from_image(net, img_bgr, long_side=None, threshold=0.3, device=None,
                         unet_mask=None, mode="union", dilate=2, min_area=60, scales=None,
                         ink_snap=True, strong=None, cluster_filter=True, fill_holes=True,
                         ref_bgr=None, diff_gate=True, speck_filter=True, ref_detect=False):
    """便捷封装：检测 + 融合一次到位。scales 不传时用多尺度默认值。

    :param ref_detect: 对上层译文页也跑一遍同样的检测，结果并进蒙版。
        底图检测靠的是「这一块看起来像字」，新版底图上字体/排版换了、或者
        字压在深色画面上时容易漏；而上层图里那些笔画正是要被替换掉的东西，
        直接在上面检测，能把漏掉的整块文字补回来。仍然过差异门控，
        两版完全一样的块（未翻译的拟声字）不会被盖。
    """
    prob = predict_text_mask(net, img_bgr, long_side=long_side, device=device,
                             scales=scales, threshold=threshold)
    merged = merge_masks(unet_mask, prob, threshold=threshold, mode=mode,
                         dilate=dilate, min_area=min_area,
                         img_bgr=img_bgr if ink_snap else None, ink_snap=ink_snap,
                         strong=strong, cluster_filter=cluster_filter, fill_holes=fill_holes,
                         ref_bgr=ref_bgr, diff_gate=diff_gate, speck_filter=speck_filter)
    if not ref_detect or ref_bgr is None:
        return merged
    h, w = img_bgr.shape[:2]
    ref_al = ref_bgr
    if ref_al.shape[:2] != (h, w):
        ref_al = cv2.resize(ref_al, (w, h), interpolation=cv2.INTER_AREA)
    prob_ref = predict_text_mask(net, ref_al, long_side=long_side, device=device,
                                 scales=scales, threshold=threshold)
    m_ref = merge_masks(None, prob_ref, threshold=threshold, mode="detect",
                        dilate=dilate, min_area=min_area,
                        img_bgr=ref_al if ink_snap else None, ink_snap=ink_snap,
                        strong=strong, cluster_filter=cluster_filter, fill_holes=fill_holes,
                        ref_bgr=None, diff_gate=False, speck_filter=speck_filter)
    if m_ref is None:
        return merged
    if diff_gate:
        m_ref = filter_unchanged_blocks(m_ref, img_bgr, ref_al)
    return cv2.bitwise_or(merged, m_ref)
