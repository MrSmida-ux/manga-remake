import io
import os
import re
import shutil
import atexit
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import torch
from PIL import Image
from flask import Flask, send_from_directory, send_file, request
import pythoncom
from photoshop import Session

# 必须在 torch_directml 之前导入：torch_directml 载入后，再创建 ORT 的
# DmlExecutionProvider 会话会报 E_INVALIDARG
try:
    import onnxruntime  # noqa: F401
except Exception:
    pass

# 尝试加载 AMD/Intel/NVIDIA(笔记本双卡) 等 DirectX 12 GPU 后端
try:
    import torch_directml

    HAS_DIRECTML = True
except Exception:
    HAS_DIRECTML = False


def choose_device(force_cpu=False):
    """按优先级选择推理设备：NVIDIA CUDA > DirectML(AMD/Intel等) > CPU"""
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if HAS_DIRECTML and torch_directml.is_available():
        return torch_directml.device()
    return torch.device("cpu")


def is_directml_device(device):
    """判断当前推理设备是否走 DirectML（AMD 显卡 / Intel 核显 的 DX12 通道）。

    文字检测增强是在 AMD 显卡 + DirectML 上调好参数的，
    非 AMD 环境（NVIDIA CUDA / 纯 CPU）默认回退到原来的蒙版逻辑。
    """
    return "privateuseone" in str(device).lower()


def directml_device():
    """能拿到 DirectML 设备就返回，否则返回 None。

    注意：文字检测**不看**「使用CPU生成MASK」那个开关——
    原蒙版模型体积小、放在 CPU 上也够快，但文字检测要多尺度跑大图，
    因此只要机器有 DirectML 设备就固定用它，两套模型各用各的设备。
    """
    if not HAS_DIRECTML:
        return None
    try:
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return None

from ResNetUNet import ResNetUNet
from utils import infer_single_image, ps_auto_composite_layers, match_comics_2, split_image, ps_auto_white, psd_to_jpg, \
    psd_to_png
from textdet.errors import safe_error_text

# 文字检测增强（可选）：模型或依赖缺失时自动退回原逻辑，不影响主流程
try:
    from textdet import load_text_detector

    HAS_TEXTDET = True
except Exception as _e:
    print(f"[textdet] 文字检测模块不可用，将只使用原蒙版模型：{_e}")
    HAS_TEXTDET = False


def build_text_detector(config, device):
    """按配置加载文字检测模型，返回 (detector, detect_cfg)；关闭或失败时 detector 为 None。"""
    det_model = (config.get('textDetectModel', 'dbnet') or 'dbnet').lower()
    # 旧配置里保存的 Koharu ONNX 后端在 DirectML 上会失败；即使浏览器没刷新，
    # 服务端也迁移到 PyTorch/SDPA 后端。
    if det_model == 'koharu':
        print("[textdet] 检测到旧的 Koharu ONNX 配置，自动迁移到 Koharu PyTorch")
        det_model = 'koharu_torch'
    base = int(config.get('textDetectSize', 2048) or 2048)
    scales = sorted({max(512, base // 2), max(512, base)})
    # CTD 固定 1024 方图；两种 Koharu 都固定 1920 方图；都不使用多尺度
    fixed_size = 1024 if det_model == 'ctd' else \
        (1920 if det_model in ('koharu', 'koharu_torch') else base)
    detect_cfg = {
        'long_side': fixed_size,
        'scales': tuple(scales),
        'threshold': config.get('textDetectThreshold', 0.3),
        'mode': config.get('textDetectMode', 'union'),
        'dilate': config.get('textDetectDilate', 2),
        # 译文页没改动过的块（未翻译的语气词、艺术字）不盖蒙版
        'diff_gate': config.get('textDetectDiffGate', True),
        # 挑不出笔画、或全屏看只有几像素的碎块不盖蒙版
        'speck': config.get('textDetectSpeck', True),
        # 上层译文页也检测一遍，与底图结果取并集，补底图漏掉的整块文字
        'ref_detect': config.get('textDetectRefDetect', True),
    }
    if not config.get('textDetect', True):
        print("文字检测增强：已关闭，使用原蒙版模型")
        return None, detect_cfg
    if not HAS_TEXTDET:
        return None, detect_cfg

    if det_model in ('default', 'ctd', 'koharu', 'koharu_torch'):
        # default/DBNet 跟随当前设备；CTD/Koharu ONNX 走 DirectML；Koharu PyTorch 走 ROCm SDPA
        label = {'default': 'Default (DBNet+ResNet34)', 'ctd': 'CTD',
                 'koharu': 'Koharu Layout ONNX',
                 'koharu_torch': 'Koharu Layout PyTorch'}[det_model]
        try:
            detector = load_text_detector(model=det_model, device=device if det_model == 'default' else None)
            print(f"文字检测增强：开启（检测器={label}，模式={detect_cfg['mode']}，"
                  f"输入={fixed_size}，阈值={detect_cfg['threshold']}）")
            return detector, detect_cfg
        except Exception as e:
            print(f"[textdet] {label} 检测器加载失败（{safe_error_text(e)}），回退到 DBNet")
            det_model = 'dbnet'
            detect_cfg['long_side'] = base

    # 检测模型自己选设备：有 DirectML 就用显卡，与「使用CPU生成MASK」无关
    forced = os.environ.get("TEXTDET_FORCE", "") == "1"
    det_device = device if is_directml_device(device) else directml_device()
    if det_device is None:
        if not forced:
            print(f"文字检测增强：未找到 DirectML 设备（AMD 显卡），按原逻辑运行；"
                  f"如需强制在 {device} 上跑，设置环境变量 TEXTDET_FORCE=1")
            return None, detect_cfg
        det_device = device
        print(f"文字检测增强：TEXTDET_FORCE=1，强制在 {det_device} 上运行（速度可能很慢）")

    try:
        detector = load_text_detector(device=det_device)
        print(f"文字检测增强：开启（检测器=DBNet，检测设备={det_device}，模式={detect_cfg['mode']}，"
              f"尺度={detect_cfg['scales']}，阈值={detect_cfg['threshold']}）")
        return detector, detect_cfg
    except Exception as e:
        print(f"[textdet] 检测模型加载失败，使用原蒙版模型：{safe_error_text(e)}")
        return None, detect_cfg


def open_first_psd(psd_paths):
    """队列完成后打开第一个生成的 PSD；找不到或打开失败只提示，不影响流程。"""
    for path in psd_paths:
        if not path:
            continue
        # PS 保存时会强制 .psd 后缀，调用方可能传了 .jpg，这里补一次回退
        found = next((p for p in (path, os.path.splitext(path)[0] + '.psd') if os.path.exists(p)), None)
        if not found:
            continue
        print(f"第一个 PSD：{found}")
        # 静默打开：队列刚跑完，PS 实例还在运行，通过 COM 在它内部打开文档，
        # PS 窗口不会被提到前台；拿不到实例就只提示，不退回 startfile
        try:
            import win32com.client
            pythoncom.CoInitialize()
            try:
                ps = win32com.client.GetActiveObject("Photoshop.Application")
                ps.Open(found)
            finally:
                pythoncom.CoUninitialize()
        except Exception as e:
            print(f"静默打开 PSD 失败，请手动打开：{e}")
        return found
    if psd_paths:
        print(f"未找到生成的 PSD：{psd_paths[0]}")
    return None

# 关键配置：static_folder 指定静态文件根目录为 web
# Flask 自动将 / 映射为 web/index.html，且支持访问目录内所有文件

app = Flask(__name__, static_folder='web/asset')

executor = ThreadPoolExecutor(max_workers=1)
task_ids = []
image_extensions = [".jpg", ".jpeg", ".webp", ".png", ".bmp", '.avif']


@app.route('/')
def index():
    # send_from_directory：从指定目录返回指定文件
    # 参数1：静态文件所在目录（web）；参数2：要返回的文件名（index.html）
    return send_from_directory('web', 'index.html')


@app.route('/images/<path:max_size>/<path:filepath>')
def serve_compress_img(filepath, max_size):
    filepath = unquote(filepath)
    filepath = filepath.replace('/', '\\')
    if not os.path.exists(filepath):
        print(filepath)
        return "图片不存在", 404
    max_temp = max_size.split('x')
    with Image.open(filepath) as img:
        if img.mode == 'P':
            img = img.convert('RGBA', dither=None)
        img.thumbnail((int(max_temp[0]), int(max_temp[1])), Image.Resampling.LANCZOS)
        img_byte = io.BytesIO()
        img.save(img_byte, format='webp', quality=75, optimize=True)
        img_byte.seek(0)
    return send_file(img_byte, mimetype='image/webp')


@app.route('/api/img_match', methods=['POST'])
def img_match():
    data = request.get_json(force=True)
    match_from_dir = data.get("match_from_dir", '未知路径')
    match_to_dir = data.get("match_to_dir", '未知路径')
    match_from_son = data.get("match_from_son", False)
    match_twice = data.get("match_twice", False)
    match_twice_point = data.get("match_twice_point", 100)
    match_twice_start = data.get("match_twice_start", 0.5)
    split_wide = data.get("split_wide", False)
    if not os.path.exists(match_to_dir) or not os.path.exists(match_from_dir):
        return {
            'code': 400,
            'msg': "路径不存在"
        }
    if split_wide:
        split_image(match_from_dir, match_from_son)
    # final_result = match_comics(
    #     match_to_dir, match_from_dir,
    #     similarity_threshold=similar_threshold,
    #     debug_mode=False,
    #     max_workers=5,
    #     use_align=True
    # )
    final_result = match_comics_2(
        match_to_dir, match_from_dir, match_from_son=match_from_son, match_twice=match_twice,
        match_twice_point=match_twice_point, match_twice_start=match_twice_start
    )
    r_ = '**/*' if match_from_son else '*'
    return {
        'code': 200,
        'data': {
            'match_result': final_result['match_result'],
            'match_from_num': final_result['a_num'],
            'match_dir_num': final_result['b_num'],
            'match_from_list': [
                {
                    "name": img_path.name,
                    "path": str(img_path)
                }
                for img_path in Path(match_from_dir).glob(r_)
                if img_path.is_file() and img_path.suffix.lower() in image_extensions
            ]
        }
    }


@app.route('/api/img_match_name', methods=['POST'])
def img_match_name():
    def natural_sort_key(filename):
        return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', filename)]

    def get_image_files(dir_path):
        files = []
        for f in os.listdir(dir_path):
            file_path = os.path.join(dir_path, f)
            # 只保留文件 + 后缀在允许列表内
            if os.path.isfile(file_path) and os.path.splitext(f)[1].lower() in image_extensions:
                files.append(f)
        return files

    data = request.get_json(force=True)
    match_from_dir = data.get("match_from_dir", '未知路径')
    match_to_dir = data.get("match_to_dir", '未知路径')
    if not os.path.exists(match_to_dir) or not os.path.exists(match_from_dir):
        return {
            'code': 400,
            'msg': "路径不存在"
        }
    from_files = get_image_files(match_from_dir)
    to_files = get_image_files(match_to_dir)
    # 2. 自然排序（按文件名中的数字排序）
    from_files.sort(key=natural_sort_key)
    to_files.sort(key=natural_sort_key)
    # 3. 按顺序一一配对生成结果
    result = []
    min_len = min(len(from_files), len(to_files))
    for i in range(min_len):
        match_name = from_files[i]
        raw_name = to_files[i]
        raw_path = os.path.join(match_to_dir, raw_name).replace('\\', '/')
        match_path = os.path.join(match_from_dir, match_name).replace('\\', '/')
        result.append({
            "raw": raw_name,
            "rawPath": raw_path,
            "match": match_name,
            "matchPath": match_path,
            "matchRatio": 1
        })
    return {
        'code': 200,
        'data': {
            'match_result': result,
            'match_from_list': [
                {
                    "name": img_name,
                    "path": os.path.join(match_from_dir, img_name)
                }
                for img_name in from_files
            ]
        }
    }


def start_ps_task(param, task_id):
    try:
        task_list = param['match_list']
        if not task_list:
            print('任务队列为空')
            return
        config = param['config']
        if 'no_mask' in param:
            no_mask = param['no_mask']
        else:
            no_mask = False
        models = os.listdir('weight')
        if len(models) == 0:
            print(f"weight目录下未找到模型文件")
            return
        use_model = os.path.join('weight', models[-1])
        device = choose_device(force_cpu=config['maskUseCPU'])
        print(f"使用设备：{device}")
        model = ResNetUNet(n_channels=3, n_classes=1, local_model=True)
        # DirectML 对 map_location=torch.device('privateuseone:0') 支持不好，先加载到 CPU 再转移
        model.load_state_dict(torch.load(use_model, weights_only=True, map_location='cpu'))
        model.to(device)
        model.eval()
        text_detector, detect_cfg = build_text_detector(config, device)
        temp_mask_dir = 'temp_mask'
        if config['maskTempDir']:
            temp_mask_dir = config['maskTempDir']
        os.makedirs(temp_mask_dir, exist_ok=True)
        if config['colorLv']:
            color_level = {'black': config['colorLvBlack'], 'white': config['colorLvWhite'],
                           'gray': config['colorLvGray']}
        else:
            color_level = None
        if config['blurFilter']:
            filter_blur = {'radius': config['blurFilterRadius'], 'threshold': config['blurFilterThreshold']}
        else:
            filter_blur = None
        if config['USMFilter']:
            filter_sharp = {'quantity': config['USMFilterQuantity'], 'radius': config['USMFilterRadius'],
                            'threshold': config['USMFilterThreshold']}
        else:
            filter_sharp = None
        if config['UseAction']:
            do_action = [config['UseActionGroup'], config['UseActionName']]
        else:
            do_action = None
        cv2_align = False
        color_align = False
        if config['cv2Align']:
            cv2_align = config['cv2Align']
        if config['autoColor']:
            color_align = config['autoColor']
        if config['selectionOperate']:
            selection_contract = config['selectionContract']
            selection_feather = config['selectionFeather']
        else:
            selection_contract = 0
            selection_feather = 0
        print(f'启动队列：{task_id}')
        pythoncom.CoInitialize()
        psd_outputs = []
        for item in task_list:
            bottom_img_path = item['rawPath']
            up_img_path = item['matchPath']
            if not os.path.exists(bottom_img_path):
                print(f"路径不存在：{bottom_img_path}")
            if not os.path.exists(up_img_path):
                print(f"路径不存在：{up_img_path}")
            save_psd_path = os.path.join(os.path.dirname(bottom_img_path), 'auto_PSD',
                                         os.path.splitext(item['raw'])[0] + '.psd')
            os.makedirs(os.path.dirname(save_psd_path), exist_ok=True)
            if no_mask:
                mask_path = None
            else:
                mask_path = infer_single_image(bottom_img_path, model, save_dir=temp_mask_dir, device=device,
                                                 detector=text_detector, detect_cfg=detect_cfg,
                                                 ref_path=up_img_path)
            ps_auto_composite_layers(bottom_img_path, up_img_path, mask_path,
                                     color_level=color_level,
                                     filter_blur=filter_blur,
                                     cv2_align=cv2_align,
                                     color_align=color_align,
                                     tone_align=config.get('toneAlign', True),
                                     filter_sharp=filter_sharp,
                                     selection_contract=selection_contract,
                                     selection_feather=selection_feather,
                                     do_action=do_action, filter_only_selection=config['filterOnlySelection'],
                                     auto_gray=config['autoGray'], save_psd_path=save_psd_path)
            psd_outputs.append(save_psd_path)
            # print(f"PSD已保存：{save_psd_path}")
        pythoncom.CoUninitialize()
        print(f"队列已完成...")
        if config.get('openFirstPsd', True):
            open_first_psd(psd_outputs)
        elif psd_outputs:
            print(f"第一个 PSD：{psd_outputs[0]}")
    except Exception as e:
        import traceback
        print(traceback.format_exc())
    finally:
        task_ids.remove(task_id)


def start_ps_white_task(param, task_id):
    try:
        config = param['config']
        task_path = config['match_to_dir']
        models = os.listdir('weight')
        if len(models) == 0:
            print(f"weight目录下未找到模型文件")
            return
        use_model = os.path.join('weight', models[-1])
        device = choose_device(force_cpu=config['maskUseCPU'])
        print(f"使用设备：{device}")
        model = ResNetUNet(n_channels=3, n_classes=1, local_model=True)
        # DirectML 对 map_location=torch.device('privateuseone:0') 支持不好，先加载到 CPU 再转移
        model.load_state_dict(torch.load(use_model, weights_only=True, map_location='cpu'))
        model.to(device)
        model.eval()
        text_detector, detect_cfg = build_text_detector(config, device)
        temp_mask_dir = 'temp_mask'
        if config['maskTempDir']:
            temp_mask_dir = config['maskTempDir']
        os.makedirs(temp_mask_dir, exist_ok=True)
        if config['colorLv']:
            color_level = {'black': config['colorLvBlack'], 'white': config['colorLvWhite'],
                           'gray': config['colorLvGray']}
        else:
            color_level = None
        if config['blurFilter']:
            filter_blur = {'radius': config['blurFilterRadius'], 'threshold': config['blurFilterThreshold']}
        else:
            filter_blur = None
        if config['USMFilter']:
            filter_sharp = {'quantity': config['USMFilterQuantity'], 'radius': config['USMFilterRadius'],
                            'threshold': config['USMFilterThreshold']}
        else:
            filter_sharp = None
        if config['UseAction']:
            do_action = [config['UseActionGroup'], config['UseActionName']]
        else:
            do_action = None
        if config['selectionOperate']:
            selection_contract = config['selectionContract']
            selection_feather = config['selectionFeather']
        else:
            selection_contract = 0
            selection_feather = 0
        print(f'启动队列：{task_id}')
        pythoncom.CoInitialize()
        images_ = [
            p for p in Path(task_path).glob('*')
            if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.gif', '.webp'] and p.is_file()
        ]
        psd_outputs = []
        for item in images_:
            if not os.path.exists(item):
                print(f"路径不存在：{item}")
            save_psd_path = os.path.join(task_path, 'PSD', item.with_suffix('.psd').name)
            os.makedirs(os.path.dirname(save_psd_path), exist_ok=True)
            item_path = str(item.absolute())
            mask_path = infer_single_image(item_path, model, save_dir=temp_mask_dir, device=device,
                                               detector=text_detector, detect_cfg=detect_cfg)
            ps_auto_white(item_path, mask_path, color_level=color_level,
                          filter_blur=filter_blur,
                          filter_sharp=filter_sharp,
                          selection_contract=selection_contract,
                          selection_feather=selection_feather,
                          do_action=do_action, white_opacity=config['white_opacity'],
                          auto_gray=config['autoGray'], save_psd_path=save_psd_path)
            psd_outputs.append(save_psd_path)
        pythoncom.CoUninitialize()
        print(f"队列已完成...")
        if config.get('openFirstPsd', True):
            open_first_psd(psd_outputs)
        elif psd_outputs:
            print(f"第一个 PSD：{psd_outputs[0]}")
    except Exception as e:
        import traceback
        print(traceback.format_exc())
    finally:
        task_ids.remove(task_id)


def start_ps_output_task(param, task_id):
    try:
        config = param['config']
        task_path = config['psd_dir']
        out__dir = config['psd_out_dir']
        if not os.path.exists(Path(task_path) / out__dir):
            os.makedirs(Path(task_path) / out__dir, exist_ok=True)
        pythoncom.CoInitialize()
        print(f'启动队列：{task_id}')
        for psd in Path(task_path).rglob('*.PSD'):
            psd_path = psd
            if config['color_jpg']:
                with Session() as ps:
                    ps.app.visible = False
                    doc = ps.app.open(str(psd_path))
                    layer_count = len(doc.channels)
                    if layer_count > 1:
                        psd_to_jpg(psd_path, out__dir, config['jpg_quality'])
                    else:
                        psd_to_png(psd_path, out__dir, config['png_compression'])
            else:
                psd_to_png(psd_path, out__dir, config['png_compression'])
        pythoncom.CoUninitialize()
        print(f"队列已完成...")
    except Exception as e:
        import traceback
        print(traceback.format_exc())
    finally:
        task_ids.remove(task_id)


@app.route('/api/start_ps', methods=['POST'])
def start_ps():
    data = request.get_json(force=True)
    p1 = os.path.dirname(data['match_list'][0]['matchPath'])
    p2 = os.path.dirname(data['match_list'][0]['rawPath'])
    task_id = f"{p1}:{p2}"
    if task_id in task_ids:
        return {
            'code': 400,
            'msg': '此任务正在执行！'
        }
    task_ids.append(task_id)
    executor.submit(start_ps_task, data, task_id)
    return {
        'code': 200
    }


@app.route('/api/start_ps_white_only', methods=['POST'])
def start_ps_white_only():
    data = request.get_json(force=True)
    p = data['config']['match_to_dir']
    if not os.path.exists(p):
        return {
            'code': 400,
            'msg': '输入路径不存在!'
        }
    task_id = p
    if task_id in task_ids:
        return {
            'code': 400,
            'msg': '此任务正在执行！'
        }
    task_ids.append(task_id)
    executor.submit(start_ps_white_task, data, task_id)
    return {
        'code': 200
    }


@app.route('/api/start_ps_output', methods=['POST'])
def start_ps_output():
    data = request.get_json(force=True)
    p = data['config']['psd_dir']
    if not os.path.exists(p):
        return {
            'code': 400,
            'msg': '输入路径不存在!'
        }
    task_id = p
    if task_id in task_ids:
        return {
            'code': 400,
            'msg': '此任务正在执行！'
        }
    task_ids.append(task_id)
    executor.submit(start_ps_output_task, data, task_id)
    return {
        'code': 200
    }


@app.route('/api/start_rename', methods=['POST'])
def start_rename():
    data = request.get_json(force=True)
    rename_copy = data['config']['rename_copy']
    match_list = data['match_list']
    raw_path = os.path.dirname(data['match_list'][0]['rawPath'])
    save_path = os.path.join(raw_path, os.path.basename(raw_path))
    os.makedirs(save_path, exist_ok=True)
    raw_list = os.listdir(raw_path)
    over_list = []
    if data['config']['remain_ext']:
        for item in match_list:
            source_path = item['matchPath']
            raw_name = item['raw']
            ext = os.path.splitext(source_path)[1]
            base_name = os.path.splitext(raw_name)[0]
            new_filename = base_name + ext
            dest_path = os.path.join(save_path, new_filename)
            shutil.copy2(source_path, dest_path)
            over_list.append(item['raw'])
    else:
        for item in match_list:
            shutil.copy2(item['matchPath'], os.path.join(save_path, item['raw']))
            over_list.append(item['raw'])
    if rename_copy:
        for item in raw_list:
            img_path = Path(os.path.join(raw_path, item))
            if item in over_list or img_path.is_dir() or img_path.suffix.lower() not in image_extensions:
                continue
            shutil.copy2(img_path, os.path.join(save_path, item))
    return {
        'code': 200
    }


_ahk_proc = None


def start_ps_hotkeys():
    """随项目启动 PS 校对快捷键；AHK 会盯住本进程，项目退出时一起退出。"""
    global _ahk_proc
    exe = os.path.join('G:/devTools/AutoHotkey', 'AutoHotkey64.exe')
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'PS脚本', 'PS校对按键.ahk')
    if not (os.path.exists(exe) and os.path.exists(script)):
        print(f'PS 校对快捷键未启动：缺少 {exe} 或 {script}')
        return
    try:
        _ahk_proc = subprocess.Popen([exe, script, str(os.getpid())],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        atexit.register(stop_ps_hotkeys)
        print('PS 校对快捷键已启动：Alt+Z=红色叠加  Alt+X=交换黑白  Alt+C=下一张  Alt+V=蒙版视图')
    except Exception as e:
        print(f'PS 校对快捷键启动失败：{e}')


def stop_ps_hotkeys():
    global _ahk_proc
    if _ahk_proc and _ahk_proc.poll() is None:
        try:
            _ahk_proc.terminate()
        except Exception:
            pass
    _ahk_proc = None


if __name__ == '__main__':
    start_ps_hotkeys()
    try:
        app.run(debug=False, host='0.0.0.0', port=5000)
    finally:
        stop_ps_hotkeys()
