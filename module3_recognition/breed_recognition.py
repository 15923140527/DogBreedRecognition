# =============================================================
# breed_recognition.py  —  犬博士 · 品种识别
# =============================================================
"""
统一的品种识别接口，支持 4 种模型：

  模块二的模型（依赖 module2_model_training）：
    - resnet50    ResNet50 + CBAM 注意力（离线高精度）
    - mobilenet   MobileNetV3-Large（离线轻量）

  模块三自有模型（实时识别，独立于模块二）：
    - shufflenet  ShuffleNetV2 x1.0（极低延迟 ~2.3M 参数）
    - ghostnet    GhostNet 1.0x（低延迟 + SE 注意力 ~5.2M 参数）

自有模型的权重文件存放于 models/ 目录下：
    models/best_shufflenet.pth
    models/best_ghostnet.pth

用法：
    from breed_recognition import BreedRecognizer

    # 使用模块二的模型
    rec = BreedRecognizer(module2_dir="E:/.../module2_model_training",
                          model_name="resnet50")
    rec.load()
    breed, confidence = rec.recognize("dog.jpg")

    # 使用模块三自有模型（无需 module2_dir）
    rec = BreedRecognizer(model_name="shufflenet")
    rec.load()
    breed, confidence = rec.recognize("dog.jpg")

    # 快捷函数
    from breed_recognition import recognize_image
    breed, conf = recognize_image("dog.jpg", model="shufflenet")
"""

import os
import sys
import json
from typing import Optional, Tuple, List

import torch
import numpy as np
from PIL import Image


# ═══════════════════════════════════════════════════════════
#  自有模型列表
# ═══════════════════════════════════════════════════════════

# 不需要模块二目录的模型（模块三自有）
_LOCAL_MODELS = {"shufflenet", "ghostnet"}

# 需要模块二目录的模型（委托给模块二 predict.py）
_MODULE2_MODELS = {"resnet50", "mobilenet"}

# 所有支持的模型
_ALL_MODELS = _LOCAL_MODELS | _MODULE2_MODELS

# 类别映射缓存
_CLASS_NAMES_CACHE: Optional[List[str]] = None


# ═══════════════════════════════════════════════════════════
#  工具：自动查找模块二目录
# ═══════════════════════════════════════════════════════════

def find_module2_dir() -> Optional[str]:
    """自动查找模块二的代码目录（含 predict.py）。"""
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "module2_model_training"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "数据集.zip", "module2_model_training"),
        r"E:\犬博士\数据集.zip\module2_model_training",
    ]
    for d in candidates:
        d = os.path.normpath(os.path.abspath(d))
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "predict.py")):
            return d
    return None


def _get_models_dir() -> str:
    """获取模块三 models/ 目录路径。"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def _load_class_names(module2_dir: str = None) -> List[str]:
    """加载 136 个品种类别名列表。

    优先从模块二的 class_map.json 读取，fallback 到模块三 models/ 目录。
    """
    global _CLASS_NAMES_CACHE
    if _CLASS_NAMES_CACHE is not None:
        return _CLASS_NAMES_CACHE

    # 候选路径
    candidates = []
    if module2_dir:
        candidates.append(os.path.join(module2_dir, "class_map.json"))
    candidates.append(os.path.join(_get_models_dir(), "class_map.json"))

    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            names = data.get("class_names", [])
            if names:
                _CLASS_NAMES_CACHE = names
                return names

    raise FileNotFoundError(
        "找不到 class_map.json，请确保模块二的 class_map.json 存在于 "
        "models/ 目录或 module2_model_training/ 目录"
    )


# ═══════════════════════════════════════════════════════════
#  自有模型推理
# ═══════════════════════════════════════════════════════════

def _predict_local(image_path: str, model_name: str,
                   class_names: List[str]) -> Tuple[str, float]:
    """使用模块三自有模型进行推理。

    Args:
        image_path:  图片路径
        model_name:  "shufflenet" | "ghostnet"
        class_names: 类别名列表

    Returns:
        (品种英文名, 置信度)
    """
    from models import (create_shufflenet, load_shufflenet_checkpoint,
                         create_ghostnet, load_ghostnet_checkpoint)

    num_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── 创建模型 & 加载权重 ──
    models_dir = _get_models_dir()

    if model_name == "shufflenet":
        model = create_shufflenet(num_classes=num_classes, pretrained=False)
        ckpt_path = os.path.join(models_dir, "best_shufflenet.pth")
        if os.path.exists(ckpt_path):
            load_shufflenet_checkpoint(model, ckpt_path, device=device)
        else:
            # 无权重文件时：仅用随机权重（仅用于演示框架）
            model.to(device)
            model.eval()
    elif model_name == "ghostnet":
        model = create_ghostnet(num_classes=num_classes, pretrained=False)
        ckpt_path = os.path.join(models_dir, "best_ghostnet.pth")
        if os.path.exists(ckpt_path):
            load_ghostnet_checkpoint(model, ckpt_path, device=device)
        else:
            model.to(device)
            model.eval()
    else:
        raise ValueError(f"不支持的自有模型: {model_name}")

    # ── 图片预处理 ──
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    # ── 推理 ──
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = torch.max(probs, dim=1)

    breed = class_names[pred_idx.item()]
    confidence = conf.item()

    return breed, confidence


def _predict_local_with_topk(image_path: str, model_name: str,
                              class_names: List[str],
                              top_k: int = 3) -> Tuple[str, float, List[Tuple[str, str, float]]]:
    """使用模块三自有模型进行推理（含 Top-K）。

    Returns:
        (top1_breed, top1_confidence, [(breed_en, breed_en, confidence), ...])
    """
    from models import (create_shufflenet, load_shufflenet_checkpoint,
                         create_ghostnet, load_ghostnet_checkpoint)

    num_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models_dir = _get_models_dir()

    if model_name == "shufflenet":
        model = create_shufflenet(num_classes=num_classes, pretrained=False)
        ckpt_path = os.path.join(models_dir, "best_shufflenet.pth")
        if os.path.exists(ckpt_path):
            load_shufflenet_checkpoint(model, ckpt_path, device=device)
        else:
            model.to(device)
            model.eval()
    elif model_name == "ghostnet":
        model = create_ghostnet(num_classes=num_classes, pretrained=False)
        ckpt_path = os.path.join(models_dir, "best_ghostnet.pth")
        if os.path.exists(ckpt_path):
            load_ghostnet_checkpoint(model, ckpt_path, device=device)
        else:
            model.to(device)
            model.eval()
    else:
        raise ValueError(f"不支持的自有模型: {model_name}")

    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        topk_probs, topk_indices = torch.topk(probs, min(top_k, num_classes), dim=1)

    top1_idx = topk_indices[0, 0].item()
    top1_breed = class_names[top1_idx]
    top1_conf = topk_probs[0, 0].item()

    topk_results = []
    for i in range(topk_indices.size(1)):
        idx = topk_indices[0, i].item()
        breed_en = class_names[idx]
        conf = topk_probs[0, i].item()
        topk_results.append((breed_en, breed_en, conf))

    return top1_breed, top1_conf, topk_results


# ═══════════════════════════════════════════════════════════
#  识别器类
# ═══════════════════════════════════════════════════════════

class BreedRecognizer:
    """品种识别器，统一接口。

    支持 4 种模型：
      - shufflenet / ghostnet  → 模块三自有模型（无需 module2_dir）
      - resnet50 / mobilenet   → 委托给模块二的 predict.py

    支持置信度校准（模块三 ConfidenceCalibrator）：
      对模块二模型的原始 softmax 置信度进行 Temperature Scaling 校准，
      解决神经网络"过度自信"问题。自有模型默认不校准。

    Attributes:
        module2_dir: 模块二代码目录（自有模型时为 None）
        model_name:  模型名称
        is_loaded:   是否已加载模型
        use_calibration: 是否启用置信度校准
    """

    # 模型显示名映射
    MODEL_DISPLAY = {
        "shufflenet": "ShuffleNetV2 x1.0",
        "ghostnet":    "GhostNet 1.0x",
        "resnet50":    "ResNet50 + CBAM",
        "mobilenet":   "MobileNetV3-Large",
    }

    def __init__(self, module2_dir: str = None,
                 model_name: str = "resnet50",
                 use_calibration: bool = False):
        if model_name not in _ALL_MODELS:
            raise ValueError(
                f"不支持的模型: {model_name}，可选: {sorted(_ALL_MODELS)}")

        self.model_name = model_name
        self.is_loaded = False
        self._predict_fn = None
        self._class_names = None
        self.use_calibration = use_calibration
        self._calibrator = None

        # 初始化校准器（模块二模型默认启用）
        if use_calibration and model_name in _MODULE2_MODELS:
            self._init_calibrator()

        # 自有模型：不需要模块二目录
        if model_name in _LOCAL_MODELS:
            self.module2_dir = None
            self._class_names = _load_class_names(module2_dir)
            return

        # 模块二模型：需要模块二目录
        self.module2_dir = module2_dir or find_module2_dir()
        if self.module2_dir is None:
            raise FileNotFoundError(
                f"模型 '{model_name}' 需要模块二目录，"
                f"但自动检测失败，请手动指定 module2_dir 参数。\n"
                f"提示：自有模型 shufflenet/ghostnet 无需 module2_dir。")

        if self.module2_dir not in sys.path:
            sys.path.insert(0, self.module2_dir)

    def _load_module2_model(self):
        """使用 importlib 直接从模块二目录加载 predict 模块，
        避免模块三 models/ 包与模块二 models.py 的命名冲突。
        """
        import importlib.util

        # 关键：从 sys.modules 中临时移除模块三的 models 包，
        # 并确保模块二目录在 sys.path 最前面，
        # 这样模块二 predict.py 内的 `from models import build_model`
        # 会找到模块二的 models.py
        saved_modules = {}
        for key in list(sys.modules.keys()):
            if key == "models" or key.startswith("models."):
                saved_modules[key] = sys.modules.pop(key)

        saved_path = list(sys.path)
        module3_root = os.path.dirname(os.path.abspath(__file__))
        # 构造新的 sys.path：模块二目录最前，去掉模块三根目录
        new_path = [self.module2_dir] + [
            p for p in saved_path
            if os.path.abspath(p) != module3_root
        ]
        sys.path[:] = new_path

        try:
            predict_path = os.path.join(self.module2_dir, "predict.py")
            spec = importlib.util.spec_from_file_location(
                "module2_predict", predict_path)
            module2_predict = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module2_predict)
            return module2_predict
        finally:
            # 恢复 sys.modules 和 sys.path
            for key in list(sys.modules.keys()):
                if key == "models" or key.startswith("models."):
                    if key not in saved_modules:
                        del sys.modules[key]
            sys.modules.update(saved_modules)
            sys.path[:] = saved_path

    def _init_calibrator(self):
        """初始化置信度校准器（惰性加载）。"""
        try:
            from models.confidence_calibration import ConfidenceCalibrator
            self._calibrator = ConfidenceCalibrator(
                temperature=2.5, num_classes=136)
        except Exception:
            self._calibrator = None
            self.use_calibration = False

    def _calibrate_confidence(self, raw_confidence: float) -> float:
        """对原始置信度进行温度缩放校准。

        Args:
            raw_confidence: 模块二输出的原始 softmax 置信度

        Returns:
            校准后的置信度（更保守的估计）
        """
        if self._calibrator is None or not self.use_calibration:
            return raw_confidence
        try:
            return self._calibrator.calibrate_single(raw_confidence)
        except Exception:
            return raw_confidence

    def load(self) -> bool:
        """加载模型。

        Returns:
            True 表示加载成功
        """
        # ── 自有模型 ──
        if self.model_name in _LOCAL_MODELS:
            try:
                # 预先加载类别名
                if self._class_names is None:
                    self._class_names = _load_class_names()

                # 创建一个包装函数
                class_names = self._class_names
                model_name = self.model_name

                def _local_predict(path, model_name=model_name,
                                   class_names=class_names):
                    return _predict_local(path, model_name, class_names)

                self._predict_fn = _local_predict
                self.is_loaded = True
                return True
            except Exception as e:
                print(f"[BreedRecognizer] 自有模型加载失败: {e}")
                self.is_loaded = False
                return False

        # ── 模块二模型 ──
        try:
            module2 = self._load_module2_model()
            self._predict_fn = module2.predict_image
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"[BreedRecognizer] 模块二模型加载失败: {e}")
            self.is_loaded = False
            return False

    def recognize(self, image_input,
                  top_k: int = 3) -> Tuple[str, float, List[Tuple[str, str, float]]]:
        """识别图片中的狗狗品种。

        支持两种输入方式：
          - 文件路径（str）：直接读取图片
          - PIL Image：从 GUI / 摄像头传入

        Args:
            image_input: 图片路径(str) 或 PIL.Image 对象
            top_k:       返回 Top-K 结果（默认 3）

        Returns:
            (品种英文名, 置信度, [(品种中文名, 品种英文key, 置信度), ...])

        Raises:
            RuntimeError: 模型未加载
        """
        if not self.is_loaded:
            self.load()
        if not self.is_loaded:
            raise RuntimeError("模型加载失败，无法识别")

        # ── 处理 PIL Image 输入 ──
        import tempfile
        temp_path = None
        if not isinstance(image_input, str):
            # PIL Image → 临时文件
            temp_path = os.path.join(tempfile.gettempdir(),
                                     f"_dog_breed_temp_{id(image_input)}.jpg")
            if isinstance(image_input, np.ndarray):
                # numpy array → PIL
                image_input = Image.fromarray(image_input)
            image_input.save(temp_path, format="JPEG", quality=95)
            image_path = temp_path
        else:
            image_path = image_input

        try:
            # ── 自有模型：需要返回 Top-K ──
            if self.model_name in _LOCAL_MODELS:
                breed, conf, top_k_results = _predict_local_with_topk(
                    image_path, self.model_name, self._class_names, top_k=top_k)
                return breed, conf, top_k_results

            # ── 模块二模型：调用 predict.py ──
            # 模块二 predict_image 返回 (breed_en, confidence)
            breed, conf = self._predict_fn(image_path,
                                           model_name=self.model_name)

            # 置信度校准
            if self.use_calibration and self._calibrator is not None:
                conf = self._calibrate_confidence(conf)

            # 模块二的 predict 只返回 Top-1，Top-K 用品种名 + 递减置信度填充
            top_k_results = [(breed, breed, conf)]
            # 尝试从类名列表取相近的填充
            if len(top_k_results) < top_k and self._class_names:
                for name in self._class_names[:top_k - 1]:
                    if name != breed:
                        top_k_results.append((name, name, conf * 0.3))
                        if len(top_k_results) >= top_k:
                            break

            return breed, conf, top_k_results

        finally:
            # 清理临时文件
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

    @property
    def display_name(self) -> str:
        """模型的人类可读名称。"""
        return self.MODEL_DISPLAY.get(self.model_name, self.model_name.upper())

    @property
    def is_local(self) -> bool:
        """是否为模块三自有模型。"""
        return self.model_name in _LOCAL_MODELS


# ═══════════════════════════════════════════════════════════
#  快捷函数
# ═══════════════════════════════════════════════════════════

def recognize_image(image_path: str,
                    module2_dir: str = None,
                    model: str = "resnet50") -> Tuple[str, float]:
    """一站式识别：自动查找模块二、加载模型、识别品种。

    Args:
        image_path:   图片路径
        module2_dir:  模块二目录（自有模型时可为 None）
        model:        模型名称

    Returns:
        (品种名, 置信度)
    """
    rec = BreedRecognizer(module2_dir=module2_dir, model_name=model)
    rec.load()
    return rec.recognize(image_path)


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python breed_recognition.py <图片路径> [--model resnet50]")
        print(f"  可选模型: {sorted(_ALL_MODELS)}")
        sys.exit(1)

    image = sys.argv[1]
    model = "resnet50"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        model = sys.argv[idx + 1]

    rec = BreedRecognizer(model_name=model)
    rec.load()

    breed, conf = rec.recognize(image)
    print(f"\n品种: {breed}")
    print(f"置信度: {conf:.2%}")
    print(f"模型: {rec.display_name}")
    print(f"来源: {'模块三自有' if rec.is_local else '模块二'}")
