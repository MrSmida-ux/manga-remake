# ROCm 10 升级评估与步骤（RX 7900 XTX / Windows 11）

> 评估日期：2026-12-02。基于本机实测与 AMD 公开资料，未在本机安装 ROCm。

## 结论

- **可行性：可行，条件基本齐备。** 唯一的硬门槛是项目自带 Python 3.8.10，ROCm 10 的 Windows 轮子要求 Python 3.11–3.14。
- **对本项目纯推理的提升：很小。** 蒙版模型输入只有 512×512，DirectML 已经 8ms/页；整页 3.64s 里 ROCm 能省的上限约 0.5s（~14%），而且取消“使用 CPU 生成 MASK”勾选就能拿到同样的收益。
- **对训练/其他 AI 的提升：大。** `train.py` 目前因 `torch.cuda.is_available()` 为 False 只能跑 CPU；ROCm 后自动走显卡。ComfyUI / LLM 等同理。
- **建议：** 只出图 → 先取消 CPU 蒙版勾选，不必迁移；要训练或跑别的 AI → 按下面步骤建独立环境，原环境不动，可随时回滚。

## 一、本机现状（实测）

| 项 | 值 |
| --- | --- |
| GPU | AMD Radeon RX 7900 XTX（gfx1100，RDNA 3） |
| 系统 | Windows 11 Pro，Build 26300（≥ 25H2） |
| 驱动 | 32.0.32029.2010 = Adrenalin 26.11.2，**首个支持 ROCm 10.2 的正式驱动** |
| 项目 Python | 3.8.10（自带 `python\`，EOL） |
| 现有栈 | torch 2.4.1 + torch-directml 0.2.5 + onnxruntime-directml 1.19.2 |
| 磁盘 | G: 7.3G 空闲 / C: 5.5G / E: 407G |

关键耗时（0098 实测）：

| 环节 | 现状 | 备注 |
| --- | --- | --- |
| UNet 512×512 | CPU **0.52 s/页** | 前端默认勾选“使用 CPU 生成 MASK” |
| UNet 512×512 | DirectML **0.008 s/页** | 取消勾选即可，无需 ROCm |
| 整页流程（含 CTD 文字检测） | **3.64 s/页** | 上述 CPU UNet 包含在内 |
| CTD 文字检测 | ORT DirectML 0.02–0.03 s/次 | 走 onnxruntime，不受 ROCm 影响 |
| 训练 `train.py` | 仅 CPU | `cuda` 不可用 |

## 二、可行性逐项核对

| 要求 | 本机 | 结论 |
| --- | --- | --- |
| RX 7000 桌面卡（gfx1100） | 7900 XTX | ✅ |
| Windows 11 25H2+ | Build 26300 | ✅（若为 Insider 预览版，属未验证组合，见风险） |
| Adrenalin 驱动支持 ROCm 10.x | 26.11.2 | ✅ 无需换驱动 |
| Python 3.11–3.14 | 3.8.10 | ❌ 需新装 3.11 |
| 磁盘空间 | E: 407G | ✅ 环境放 E: |
| 与 torch-directml 共存 | — | ❌ 同一环境只能二选一；ROCm 环境不装 torch-directml |
| PS 自动化（COM / pywin32） | — | ✅ 项目必须留 Windows，不能整体搬 WSL |

ROCm 10 的 Windows 原生路线**不需要单独装 HIP SDK**：`torch[device-gfx1100]` 附加项会自动装匹配的 ROCm 运行时。

## 三、提升评估（实测推算）

| 场景 | 现在 | ROCm 10 后 | 提升 |
| --- | --- | --- | --- |
| 蒙版 UNet（512） | CPU 0.52s/页（默认） | ~0.01s/页 | **省 ~0.5s/页**，但 DirectML 同样能做到 |
| 整页（0098） | 3.64s | ~3.1s | 约 -14%，上限就这么多 |
| CTD 文字检测 | ORT DirectML | 不变 | 0（Windows 没有 ORT 的 ROCm EP） |
| 训练蒙版模型 | CPU | GPU | 预计 10 倍以上（需实测） |
| ComfyUI / LLM 等 | DML/ZLUDA | ROCm | 明显，但与本项目无关 |

注意：新闻里“ROCm 10 比 ROCm 7 快 3.3 倍”是 MI355X 跑大模型的数据，不适用于 7900 XTX 上的 512×512 UNet。

## 四、升级步骤

以下全部是**平行环境**，不改动现有 `python\`、`start.bat`、系统 PATH。

### 0. 记录现状（便于回滚）

```bat
cd /d E:\project\manga-remake
python\python.exe -m pip freeze > E:\Temp\env-py38-freeze.txt
```

### 1. 安装 Python 3.11（64 位）

- 从 python.org 下载 3.11 最新补丁版，安装到 `G:\devTools\python311`；
- 安装时**不要**勾选 “Add python.exe to PATH”，避免影响现有环境；
- 校验：

```bat
G:\devTools\python311\python.exe --version
```

> 选 3.11 而不是 3.13：项目锁定的 numpy / scikit-learn / scikit-image / pillow-avif-plugin 都有 cp311 轮子，改动最小；AMD 官方轮子也覆盖 cp311。
>
> 2026-12-02 已按此装好 **Python 3.11.9**（3.11 最后一个带二进制安装包的版本）：`G:\devTools\python311`，未进 PATH、未注册 py 启动器。

### 2. 建独立虚拟环境（放 E 盘）

```bat
G:\devTools\python311\python.exe -m venv E:\project\manga-remake-rocm\venv
set PIP_CACHE_DIR=E:\Temp\pip-cache
set TEMP=E:\Temp\pip-tmp
set TMP=E:\Temp\pip-tmp
E:\project\manga-remake-rocm\venv\Scripts\python.exe -m pip install -U pip setuptools wheel
```

> C 盘只剩 5.5G，务必把 pip 缓存和临时目录指到 E 盘，否则可能装到一半空间不足。

### 3. 安装 ROCm 10.2 版 PyTorch（gfx1100）

```bat
E:\project\manga-remake-rocm\venv\Scripts\python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ ^
  "torch[device-gfx1100]==2.13.0+rocm10.2.0" ^
  "torchvision[device-gfx1100]==0.28.0+rocm10.2.0"
```

- 这组版本在 AMD 索引里确认有 **cp311 + win_amd64** 轮子，且是官方文档验证过的搭配；
- 不要装 `torch-directml`；不要从 PyPI 装 `torch`（会拉 CUDA/CPU 版覆盖）；
- 索引里的 `torch 2.15` 暂时没有对应的 `torchvision 0.30` Windows 轮子，先不要追新。

### 4. 安装其余依赖（避开 requirements.txt 里的 torch 两行）

```bat
E:\project\manga-remake-rocm\venv\Scripts\python.exe -m pip install ^
  Flask==3.0.3 numpy==1.26.4 opencv-python==4.10.0.84 ^
  photoshop-python-api==0.24.1 pillow==10.4.0 pillow-avif-plugin==1.4.6 ^
  pywin32==311 scikit-learn==1.3.2 scikit-image==0.21.0 tqdm==4.67.1 einops ^
  onnxruntime-directml==1.19.2
```

> **为什么不是 requirements.txt 里的版本**：py3.11 上 `opencv-python 4.12.0.88` 强制要求 numpy≥2，而 scikit-image 0.21 / scikit-learn 1.3.2 是按 numpy 1.x ABI 编译的，装 numpy 2 会直接 import 失败。opencv 4.10 用的是同一套 Python API，numpy 1.x 可用；numpy 取 1.26.4（比 1.24.4 对新轮子更稳，实测与 torchvision/opencv 无冲突）。不要直接 `pip install -r requirements.txt`，那会把 torch 2.4.1 装回来。

### 5. 验证 ROCm

```bat
E:\project\manga-remake-rocm\venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); x=torch.randn(2048,2048,device='cuda'); y=x@x; torch.cuda.synchronize(); print(float(y[0,0]))"
```

预期：版本含 `+rocm10.2.0`、`True`、`Radeon RX 7900 XTX`。首次运行会编译内核，慢几十秒属正常。

### 6. 启动项目

```bat
cd /d E:\project\manga-remake
E:\project\manga-remake-rocm\venv\Scripts\python.exe web.py
```

- 浏览器打开 http://127.0.0.1:5000；
- **必须取消“使用 CPU 生成 MASK”勾选**，否则仍然跑 CPU，ROCm 等于没装；
- 生成蒙版时日志应出现 `使用设备：cuda`；
- CTD 默认仍走 onnxruntime-directml，无需改动；
- 如果切到 DBNet：没有 torch_directml 时会被跳过，需要设 `TEXTDET_FORCE=1` 让它跑在 ROCm 上。

### 7. 一致性 + 性能对比

用同一张 0098 分别跑旧环境与新环境，对比蒙版和耗时：

```bat
python\python.exe -m pip freeze > E:\Temp\env-old.txt
E:\project\manga-remake-rocm\venv\Scripts\python.exe -m pip freeze > E:\Temp\env-rocm.txt
```

- 蒙版：比较两张 PNG 的非零像素数、逐像素差异和 IoU，建议 IoU ≥ 0.999；GPU 浮点顺序不同，边缘可能有个位数像素差异；
- 耗时：记录整页时间；预期 3.6s → 3.1s 左右；
- 若蒙版差异明显或算子报错回退 CPU，先记录日志再决定是否继续。

### 实测结果（2026-12-02，本机已完成）

Python 3.11.9 + venv（`E:\project\manga-remake-rocm\venv`）已装好，torch/torchvision 及 ROCm 运行时共 20 个包安装成功。

| 项 | 结果 |
| --- | --- |
| `torch.__version__` | `2.13.0+rocm10.2.0` |
| `torch.cuda.is_available()` / 设备名 | `True` / `AMD Radeon RX 7900 XTX` |
| 512×512 UNet 热态（0098） | **0.039–0.041 s/页**（CPU 3.8 环境同图 0.249 s/页，约 6 倍） |
| 首帧开销 | 每进程首次约 6.6 s（MIOpen 编译/加载内核），之后恢复正常 |
| 蒙版一致性 | 与 CPU 版逐像素相同：差异 0 px，IoU 1.0，非零像素 55590 |
| CTD 文字检测 | 后端 `ort`（DirectML），单次约 0.19 s（含融合后处理） |
| `import web` | 通过，`choose_device()` 返回 `cuda` |

### 8. 回滚

- 原 `python\` 目录、`start.bat`、系统 PATH 均未改动，双击 `start.bat` 即可回到原环境；
- 不需要时直接删除 `E:\project\manga-remake-rocm` 和 `G:\devTools\python311`；
- 驱动未改动，无需回滚。

## 五、已知风险与坑

1. **驱动 26.11.2 是首个支持 ROCm 10.2 的版本**，属于新组合；若出现不稳定，保留安装包以便回退上一版驱动。
2. **Windows 原生 ROCm 仍是较新路线**，个别算子可能回落到 CPU 并打印警告；以实测为准。
3. **Build 26300 若为 Insider 预览版**，AMD 未验证；正式版 25H2（26200+）更稳。
4. **不要装 HIP SDK**：多架构轮子自带运行时，装了反而容易版本打架。
5. **不要混装 torch**：同一环境里出现 PyPI 的 torch 会覆盖 ROCm 版，表现为 `torch.cuda.is_available()` 为 False。
6. **磁盘**：ROCm 运行时 + 轮子体积较大，环境和缓存都放 E 盘；C 盘 5.5G 不够折腾。
7. **首次推理慢**：ROCm 首次会编译/加载内核，几十秒后恢复正常。
8. **WSL2 路线不可行**：本项目靠 COM 驱动 Windows 版 PS，不能整体搬进 WSL。
9. **scikit-learn 必须先于 torch 导入会炸**：先 `import sklearn` 再 `import torch` 会报 `OSError: [WinError 1114] DLL 初始化例程失败`（ROCm 运行时 preload 冲突）。项目里的 `web.py` / `train.py` 都是 torch 先导入，没影响；自己写测试脚本时把 `import torch` 放最前面。
10. **MIOpen 首帧慢属正常**：每进程第一次卷积会编译内核（约 6.6 s），web 服务启动后第一页慢、后面 0.04 s/页；日志里的 `MIOpen: Warning ... fdb/lgbm` 可忽略。

## 六、资料来源

- AMD Adrenalin 26.11.2 发布说明（驱动 32.0.32029.2010，支持 ROCm 10.2）：https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-26-11-2.html
- ComfyUI 手动安装（Windows AMD 多架构轮子、gfx1100 对应 7900 XT/XTX、无需 HIP SDK）：https://docs.comfy.org/zh/installation/manual_install
- AMD 轮子索引（torch / torchvision 的 cp311 win_amd64 版本）：https://stable.repo.amd.com/rocm/whl-next/torch/ 、 https://stable.repo.amd.com/rocm/whl-next/torchvision/
- PyTorch 2.15 发布说明（ROCm 10.0 轮子、TheRock 基础）：https://aihot.news/items/uemhjbeijkwq15dzl7arehc5c
- ROCm 10.2 发布（2026-11-18）：https://view.inews.qq.com/k/20261119A0F56600
- Windows 7900XTX 部署 ROCm + PyTorch 实操：https://blog.csdn.net/gitblog_00858/article/details/162719192
- Windows AMD 显卡 PyTorch 支持范围说明：https://blog.csdn.net/zhangfeng1133/article/details/163676901
