"""文字检测增强（从 manga-translator-AMD 移植）

只使用 DBNet 检测模型的 **mask 分支**（文字像素分割），
不做 bbox 后处理，所以不需要 pyclipper / shapely 这类依赖。
"""

from .detector import (
    load_detector,
    find_weight,
    predict_text_mask,
    merge_masks,
    text_mask_from_image,
)

__all__ = [
    "load_detector",
    "find_weight",
    "predict_text_mask",
    "merge_masks",
    "text_mask_from_image",
]
