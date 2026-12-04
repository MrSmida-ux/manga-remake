"""文字检测增强（从 manga-translator-AMD 移植）

两个可选检测器，都只取像素级输出，不做 bbox 后处理，
所以不需要 pyclipper / shapely 这类依赖：

- dbnet：DBNet + resnet34，取 **mask 分支**；
- ctd：comic-text-detector（OpenCV DNN 跑 ONNX，seg + 文字行概率）；
- koharu：Koharu Layout HighRes（RF-DETR Seg 2XL，实例分割 text/SFX）。
"""

from .detector import (
    load_detector,
    find_weight,
    predict_text_mask,
    merge_masks,
    text_mask_from_image,
)


def load_text_detector(model="dbnet", device=None, weight_path=None):
    """按配置加载检测器：dbnet（默认）/ ctd（comic-text-detector）。"""
    model = (model or "dbnet").lower()
    if model in ("ctd", "comic", "comictextdetector"):
        from .ctd import load_ctd
        return load_ctd(weight_path=weight_path)
    if model in ("koharu", "layout", "koharu-layout", "rf-detr"):
        from .koharu import load_koharu
        return load_koharu(weight_path=weight_path)
    if model in ("koharu_torch", "koharu-torch", "koharupt", "rfdetr"):
        from .koharu_torch import load_koharu_torch
        return load_koharu_torch(device=device, weight_path=weight_path)
    if model in ("default", "mit", "manga-translator"):
        from .default_detector import load_default
        return load_default(device=device)
    return load_detector(weight_path=weight_path, device=device)


__all__ = [
    "load_detector",
    "load_text_detector",
    "find_weight",
    "predict_text_mask",
    "merge_masks",
    "text_mask_from_image",
]
