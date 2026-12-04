# -*- coding: utf-8 -*-
"""安全地格式化 Windows 上的本地化错误信息。

onnxruntime-directml 在 CUDA/ROCm 混跑的机器上偶尔会把 DirectML 的
GBK/本地化错误字节塞进异常对象，直接 f"{e}" 会再抛一次
UnicodeDecodeError，把真正的 OOM 原因遮掉。
"""


def safe_error_text(exc):
    """返回可读的错误文本；不会因异常消息编码问题再次抛错。"""
    if isinstance(exc, UnicodeDecodeError) and isinstance(exc.object, (bytes, bytearray)):
        raw = bytes(exc.object)
        for enc in ("gb18030", "utf-8", "mbcs"):
            try:
                text = raw.decode(enc, errors="replace").strip()
                if text:
                    return text
            except Exception:
                pass
        return repr(raw[:512])
    try:
        return str(exc)
    except Exception:
        return repr(exc)
