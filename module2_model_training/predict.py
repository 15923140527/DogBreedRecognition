# =============================================================
# predict.py  —  宠物品种识别 · 可直接调用的推理模块
# =============================================================
"""
══════════════════════════════════════════════════════════════
  本文件为「系统集成同学」提供可直接调用的识别函数。
  不需要看懂内部代码，只需要看下面的函数说明，照着调用即可。

  ★ 使用前提：
     1. 确保 checkpoints/ 目录下有训练好的 .pth 权重文件
     2. 确保 class_map.json 文件存在（品种→编号对照表）
     3. conda activate pytorch 环境已激活
══════════════════════════════════════════════════════════════

┌──────────────────────────────────────────────────────────┐
│  ★★★  可直接调用的函数（按推荐使用顺序排列）  ★★★        │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  ① predict_image(image_path, model_name)                 │
│     识别单张狗照片 → 返回 (品种名, 置信度)                 │
│                                                          │
│  ② predict_top_k(image_path, model_name, k=5)            │
│     识别单张狗照片 → 返回 top-k 个候选品种                 │
│                                                          │
│  ③ predict_folder(folder_path, model_name)               │
│     批量识别整个文件夹的狗照片 → 返回 CSV 结果             │
│                                                          │
│  ④ load_model(model_name)                                │
│     手动加载模型（通常不需要，上面的函数会自动调用）         │
│                                                          │
└──────────────────────────────────────────────────────────┘
"""

import os
import json
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# 把当前目录加入路径，确保能 import 同目录下的 models 和 config
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from models import build_model


# ═══════════════════════════════════════════════════════════
#  内部工具（不用管）
# ═══════════════════════════════════════════════════════════

_MODEL_CACHE = {}           # 缓存已加载的模型，避免重复加载
_CLASS_NAMES_CACHE = None   # 缓存品种名列表


def _get_device():
    """自动选择 GPU（如果可用）否则 CPU。"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_class_names():
    """加载品种名列表（从 class_map.json）。"""
    global _CLASS_NAMES_CACHE
    if _CLASS_NAMES_CACHE is not None:
        return _CLASS_NAMES_CACHE

    map_path = os.path.join(os.path.dirname(__file__), "class_map.json")
    with open(map_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    _CLASS_NAMES_CACHE = data["class_names"]
    return _CLASS_NAMES_CACHE


def _get_transform():
    """图像预处理：缩放 + 归一化（和训练时一致）。"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD),
    ])


# ═══════════════════════════════════════════════════════════
#  ④ load_model — 加载训练好的模型
# ═══════════════════════════════════════════════════════════
def load_model(model_name: str = "mobilenet"):
    """
    ★ 函数名: load_model
    ★ 作用:   加载训练好的模型权重，返回可直接推理的模型对象。
              通常不需要手动调用，predict_image 等函数会自动调用。

    参数:
        model_name : str  — 模型名称，可选 "mobilenet" 或 "resnet50"（默认 "mobilenet"）

    返回值:
        model : PyTorch 模型对象（已设为 eval 模式，放在 GPU/CPU 上）

    调用示例:
        model = load_model("mobilenet")
    """
    name = model_name.lower().strip()
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]

    device = _get_device()

    # 查找权重文件
    base_dir = os.path.dirname(__file__)
    ckpt_path = os.path.join(base_dir, "checkpoints", f"best_{name}.pth")

    if not os.path.exists(ckpt_path):
        # 尝试备选路径
        alt_path = os.path.join(base_dir, "checkpoints", f"best_{model_name}.pth")
        if os.path.exists(alt_path):
            ckpt_path = alt_path
        else:
            raise FileNotFoundError(
                f"\n找不到模型权重文件！\n"
                f"  请确认以下文件存在:\n"
                f"  {ckpt_path}\n"
                f"  或先运行训练: python main.py --models {name} --epochs 10"
            )

    print(f"[predict] 加载模型: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # 从权重文件中读取类别数
    num_classes = checkpoint.get("num_classes", len(_load_class_names()))

    # 构建模型并加载权重
    model = build_model(name, num_classes=num_classes)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    _MODEL_CACHE[name] = model
    print(f"[predict] 模型加载完成，品种数: {num_classes}，设备: {device}")
    return model


# ═══════════════════════════════════════════════════════════
#  ① predict_image — 识别单张狗照片（最常用！）
# ═══════════════════════════════════════════════════════════
def predict_image(image_path: str, model_name: str = "mobilenet"):
    """
    ★ 函数名: predict_image
    ★ 作用:   识别一张狗照片是什么品种，返回品种名和置信度。

    参数:
        image_path : str  — 狗照片的文件路径（支持 .jpg / .png / .jpeg）
        model_name : str  — 使用哪个模型，可选 "mobilenet"（默认，快速）或 "resnet50"（更准但更慢）

    返回值:
        (breed_name, confidence) : tuple
            breed_name : str   — 预测的品种名（英文），如 "Golden Retriever"
            confidence : float — 置信度，范围 0~1，越高越确定

    调用示例:
        >>> breed, conf = predict_image("D:/照片/我的狗.jpg")
        >>> print(f"品种: {breed}, 置信度: {conf:.2%}")
        品种: Golden Retriever, 置信度: 94.32%

        >>> # 用 ResNet50（更准但更慢）
        >>> breed, conf = predict_image("D:/照片/我的狗.jpg", model_name="resnet50")
    """
    # 1. 加载模型
    model = load_model(model_name)
    device = _get_device()

    # 2. 加载并预处理图片
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    img = Image.open(image_path).convert("RGB")
    transform = _get_transform()
    tensor = transform(img).unsqueeze(0).to(device)   # [1, 3, 224, 224]

    # 3. 推理
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)          # 转为概率
        max_prob, max_idx = probs.max(dim=1)

    # 4. 获取品种名
    class_names = _load_class_names()
    breed_name = class_names[max_idx.item()]
    confidence = max_prob.item()

    return breed_name, confidence


# ═══════════════════════════════════════════════════════════
#  ② predict_top_k — 识别一张图，返回前 k 个可能品种
# ═══════════════════════════════════════════════════════════
def predict_top_k(image_path: str, model_name: str = "mobilenet", k: int = 5):
    """
    ★ 函数名: predict_top_k
    ★ 作用:   识别一张狗照片，返回可能性最高的 k 个品种及其置信度。
              适合需要展示多个候选结果的场景（如 App 界面展示 top-3）。

    参数:
        image_path : str  — 狗照片的文件路径
        model_name : str  — 模型名称，"mobilenet" 或 "resnet50"
        k          : int  — 返回前几个候选品种（默认 5）

    返回值:
        results : list of tuple
            每个元素为 (品种名, 置信度)，按置信度从高到低排序
            例如: [("Golden Retriever", 0.94), ("Labrador", 0.03), ...]

    调用示例:
        >>> results = predict_top_k("D:/照片/我的狗.jpg", k=3)
        >>> for breed, conf in results:
        ...     print(f"  {breed}: {conf:.2%}")
          Golden Retriever: 94.32%
          Labrador Retriever: 3.15%
          Flat-Coated Retriever: 1.02%
    """
    model = load_model(model_name)
    device = _get_device()

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    img = Image.open(image_path).convert("RGB")
    tensor = _get_transform()(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)

    # 取 top-k
    top_probs, top_indices = probs.topk(min(k, probs.size(1)), dim=1)

    class_names = _load_class_names()
    results = []
    for prob, idx in zip(top_probs[0].tolist(), top_indices[0].tolist()):
        results.append((class_names[idx], prob))

    return results


# ═══════════════════════════════════════════════════════════
#  ③ predict_folder — 批量识别整个文件夹的狗照片
# ═══════════════════════════════════════════════════════════
def predict_folder(folder_path: str, model_name: str = "mobilenet",
                   output_csv: str = None):
    """
    ★ 函数名: predict_folder
    ★ 作用:   批量识别一个文件夹里所有狗照片，输出每张图的预测结果。

    参数:
        folder_path : str  — 存放狗照片的文件夹路径
        model_name  : str  — 模型名称，"mobilenet" 或 "resnet50"
        output_csv  : str  — （可选）结果保存的 CSV 文件路径，
                             如果不填则默认保存到文件夹同目录下

    返回值:
        results : list of dict
            每个元素包含: filename, breed, confidence
            同时会打印进度条并保存 CSV 文件

    调用示例:
        >>> results = predict_folder("D:/待识别狗照片/")
        >>> # 结果自动保存到 D:/待识别狗照片_predictions.csv
        >>> for r in results[:5]:
        ...     print(f"{r['filename']} → {r['breed']} ({r['confidence']:.2%})")
    """
    if not os.path.isdir(folder_path):
        raise NotADirectoryError(f"文件夹不存在: {folder_path}")

    model = load_model(model_name)
    device = _get_device()
    class_names = _load_class_names()
    transform = _get_transform()

    # 收集所有图片文件
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_files = [f for f in os.listdir(folder_path)
                 if os.path.splitext(f)[1].lower() in img_exts]

    if not img_files:
        print(f"[predict] 文件夹中没有找到图片文件: {folder_path}")
        return []

    print(f"[predict] 开始批量识别 {len(img_files)} 张图片...")

    results = []
    for i, fname in enumerate(img_files):
        img_path = os.path.join(folder_path, fname)
        try:
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(tensor)
                probs = torch.softmax(outputs, dim=1)
                max_prob, max_idx = probs.max(dim=1)

            breed = class_names[max_idx.item()]
            conf  = max_prob.item()
            results.append({"filename": fname, "breed": breed, "confidence": conf})

            # 每 10 张打印一次进度
            if (i + 1) % 10 == 0 or i == len(img_files) - 1:
                print(f"  [{i+1}/{len(img_files)}] {fname} → {breed} ({conf:.2%})")

        except Exception as e:
            print(f"  [警告] 处理 {fname} 时出错: {e}")
            results.append({"filename": fname, "breed": "ERROR", "confidence": 0})

    # 保存 CSV
    if output_csv is None:
        output_csv = os.path.join(os.path.dirname(folder_path),
                                  os.path.basename(folder_path.rstrip("/\\"))
                                  + "_predictions.csv")
    _save_results_csv(results, output_csv)

    print(f"\n[predict] 识别完成！共 {len(results)} 张图片")
    print(f"[predict] 结果已保存到: {output_csv}")
    return results


def _save_results_csv(results, csv_path):
    """内部函数：将预测结果保存为 CSV 文件。"""
    import csv
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "breed", "confidence"])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "filename": r["filename"],
                "breed": r["breed"],
                "confidence": f"{r['confidence']:.6f}",
            })


# ═══════════════════════════════════════════════════════════
#  命令行入口：直接运行 python predict.py <图片路径>
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    命令行使用方式：

    # 识别单张图片（默认用 MobileNetV3）
    python predict.py D:/照片/我的狗.jpg

    # 指定用 ResNet50
    python predict.py D:/照片/我的狗.jpg --model resnet50

    # 显示 top-5 候选
    python predict.py D:/照片/我的狗.jpg --top 5

    # 批量识别整个文件夹
    python predict.py D:/照片/狗照片文件夹/ --folder
    """
    import argparse

    parser = argparse.ArgumentParser(description="犬博士 · 宠物品种识别")
    parser.add_argument("path", help="图片路径 或 文件夹路径（需加 --folder）")
    parser.add_argument("--model", default="mobilenet",
                        choices=["mobilenet", "resnet50"],
                        help="模型选择（默认 mobilenet）")
    parser.add_argument("--top", type=int, default=1,
                        help="显示前 k 个候选品种")
    parser.add_argument("--folder", action="store_true",
                        help="识别整个文件夹")
    args = parser.parse_args()

    if args.folder:
        predict_folder(args.path, model_name=args.model)
    else:
        if args.top > 1:
            results = predict_top_k(args.path, model_name=args.model, k=args.top)
            print(f"\n{'='*50}")
            print(f"  图片: {args.path}")
            print(f"  Top-{args.top} 预测结果:")
            for rank, (breed, conf) in enumerate(results, 1):
                bar = "█" * int(conf * 30)
                print(f"  #{rank}  {breed:<35s}  {conf:.2%}  {bar}")
            print(f"{'='*50}")
        else:
            breed, conf = predict_image(args.path, model_name=args.model)
            print(f"\n{'='*50}")
            print(f"  图片: {args.path}")
            print(f"  品种: {breed}")
            print(f"  置信度: {conf:.2%}")
            print(f"{'='*50}")
