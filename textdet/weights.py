# -*- coding: utf-8 -*-
"""检测权重的按需下载（用到检测器时才拉，放进 weight_det/ 缓存）。

- 国内镜像 / 源站多地址依次尝试，任一成功即返回；
- 流式写 .part，支持断点续传，成功后原子改名，避免半成品被当成有效权重；
- 下载/校验失败抛异常，由上层按原逻辑回退，不影响主流程。
"""

import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mb(n):
    return f"{n / (1024 * 1024):.1f}MB"


def _download_one(url, dest, min_bytes, log):
    """从单个 url 下载到 dest.part，校验大小后原子改名。"""
    import urllib.request

    part = dest + ".part"
    resume = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"User-Agent": "manga-remake/textdet"}
    if resume:
        headers["Range"] = f"bytes={resume}-"
    req = urllib.request.Request(url, headers=headers)
    last = resume
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            length = resp.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None
            status = getattr(resp, "status", 200)
            if status == 206 and total is not None:
                total += resume          # Range 响应的 Length 只是剩余部分
            else:
                resume = 0               # 服务器不支持 Range，从头下
            with open(part, "wb" if resume == 0 else "ab") as f:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    resume += len(chunk)
                    if total and (resume - last) >= max(total // 20, 5 << 20):
                        log(f"    {mb(resume)} / {mb(total)}")
                        last = resume
    except Exception:
        if resume > 0 and os.path.exists(part):
            log(f"    下载中断，已保留 {mb(resume)} 断点，下次续传")
        raise

    size = os.path.getsize(part) if os.path.exists(part) else 0
    if size < min_bytes:
        if os.path.exists(part):
            os.remove(part)
        raise IOError(f"权重下载不完整（{mb(size)} < {mb(min_bytes)}）")
    os.replace(part, dest)
    return dest


def ensure_weight(weight_path, urls, min_bytes, label, default_name, log=print):
    """权重已存在且大小正常就直接返回；否则按需下载。失败抛最后一个异常。"""
    if weight_path and os.path.exists(weight_path) and os.path.getsize(weight_path) >= min_bytes:
        return weight_path
    dest = weight_path or os.path.join(_ROOT, "weight_det", default_name)
    d = os.path.dirname(dest)
    if d:
        os.makedirs(d, exist_ok=True)
    log(f"[{label}] 未找到权重，自动下载约 {mb(min_bytes)} 到 {os.path.basename(dest)} ...")
    last_err = None
    for url in urls:
        try:
            return _download_one(url, dest, min_bytes, log)
        except Exception as e:
            last_err = e
            log(f"[{label}] 源 {url.split('/')[2]} 失败：{e}")
    raise last_err
