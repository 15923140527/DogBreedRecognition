# 犬博士 · 模块2 API 接口文档

> **写给系统集成的同学：** 本文档列出了模块2提供的所有可直接调用的函数，你不需要看懂内部代码，照着调用即可。

---

## 📁 需要给队友的文件清单

| 文件 | 说明 | 必须？ |
|------|------|--------|
| `predict.py` | ★ 识别函数模块（你直接 import 用） | ✅ 必须 |
| `models.py` | 模型结构定义（predict.py 会自动引用） | ✅ 必须 |
| `config.py` | 配置文件（predict.py 会自动引用） | ✅ 必须 |
| `class_map.json` | 品种名 → 编号对照表 | ✅ 必须 |
| `class_to_idx.json` | 同上（备选格式） | 可选 |
| `checkpoints/best_mobilenet.pth` | MobileNetV3 训练好的权重 | 至少一个 |
| `checkpoints/best_resnet50.pth` | ResNet50+CBAM 训练好的权重 | 至少一个 |

---

## 🔧 环境要求

```bash
conda activate pytorch          # 需要 PyTorch + torchvision
pip install pillow              # 图片读取（通常已装）
```

---

## ⭐ 函数一：predict_image（最常用！）

### 作用
识别一张狗照片是什么品种。

### 函数签名
```python
predict_image(image_path, model_name="mobilenet")
```

### 参数
| 参数 | 类型 | 说明 |
|------|------|------|
| `image_path` | str | 狗照片的路径，支持 `.jpg` `.png` `.jpeg` |
| `model_name` | str | 模型选择：`"mobilenet"`（默认，速度快）或 `"resnet50"`（更准但慢） |

### 返回值
`(breed_name, confidence)` — 元组
- `breed_name`: 品种名（英文），如 `"Golden Retriever"`
- `confidence`: 置信度，0~1 之间的小数，如 `0.9432` 表示 94.32% 确定

### 调用示例
```python
from predict import predict_image

# 示例1：最简单用法
breed, conf = predict_image("D:/照片/我的狗.jpg")
print(f"品种: {breed}")
print(f"置信度: {conf:.2%}")
# 输出:
# 品种: Golden Retriever
# 置信度: 94.32%

# 示例2：用 ResNet50（更准但稍慢）
breed, conf = predict_image("D:/照片/我的狗.jpg", model_name="resnet50")
```

---

## ⭐ 函数二：predict_top_k（展示多个候选）

### 作用
识别一张狗照片，返回可能性最高的 k 个候选品种（适合 App 里展示"可能是以下品种..."）。

### 函数签名
```python
predict_top_k(image_path, model_name="mobilenet", k=5)
```

### 参数
| 参数 | 类型 | 说明 |
|------|------|------|
| `image_path` | str | 图片路径 |
| `model_name` | str | `"mobilenet"` 或 `"resnet50"` |
| `k` | int | 返回前几个候选（默认 5） |

### 返回值
`list of (breed, confidence)` — 按置信度从高到低排序

### 调用示例
```python
from predict import predict_top_k

results = predict_top_k("D:/照片/我的狗.jpg", k=3)
for rank, (breed, conf) in enumerate(results, 1):
    print(f"第{rank}名: {breed} ({conf:.2%})")
# 输出:
# 第1名: Golden Retriever (94.32%)
# 第2名: Labrador Retriever (3.15%)
# 第3名: Flat-Coated Retriever (1.02%)
```

---

## ⭐ 函数三：predict_folder（批量识别）

### 作用
批量识别一个文件夹里所有的狗照片，自动生成 CSV 结果文件。

### 函数签名
```python
predict_folder(folder_path, model_name="mobilenet", output_csv=None)
```

### 参数
| 参数 | 类型 | 说明 |
|------|------|------|
| `folder_path` | str | 文件夹路径 |
| `model_name` | str | 模型选择 |
| `output_csv` | str | （可选）CSV 保存路径，不填则自动生成 |

### 返回值
`list of dict`，每个元素：`{"filename": ..., "breed": ..., "confidence": ...}`

同时自动保存 CSV 文件。

### 调用示例
```python
from predict import predict_folder

# 批量识别整个文件夹
results = predict_folder("D:/待识别的狗照片/")
# 结果自动保存到: D:/待识别的狗照片_predictions.csv

# 查看前5条结果
for r in results[:5]:
    print(f"{r['filename']} → {r['breed']} ({r['confidence']:.2%})")
```

---

## 📊 训练日志

训练完成后，日志文件自动保存在 `logs/` 目录下：

| 文件 | 说明 |
|------|------|
| `logs/history_mobilenet.json` | MobileNetV3 每个 epoch 的 loss/acc 记录 |
| `logs/history_resnet50.json` | ResNet50+CBAM 每个 epoch 的 loss/acc 记录 |

### 日志文件格式示例
```json
{
  "model_name": "mobilenet",
  "train_loss": [4.523, 3.891, 3.452, ...],
  "train_acc":  [0.123, 0.245, 0.367, ...],
  "val_loss":   [3.987, 3.521, 3.102, ...],
  "val_acc":    [0.189, 0.312, 0.445, ...],
  "best_val_acc": 0.7234,
  "best_epoch": 8,
  "param_count": 4234567,
  "train_time_s": 3600.5
}
```

### 队友如何读取日志
```python
import json

with open("logs/history_mobilenet.json", "r") as f:
    history = json.load(f)

print(f"最佳验证准确率: {history['best_val_acc']:.2%}")
print(f"训练耗时: {history['train_time_s']:.0f} 秒")
print(f"每个 epoch 的验证准确率: {history['val_acc']}")
```

---

## 🖥 命令行使用（不需要写代码）

如果你不想写 Python 代码，也可以直接在命令行使用：

```bash
# 识别单张图片
python predict.py D:/照片/我的狗.jpg

# 用 ResNet50 识别
python predict.py D:/照片/我的狗.jpg --model resnet50

# 显示 top-5 候选
python predict.py D:/照片/我的狗.jpg --top 5

# 批量识别整个文件夹
python predict.py D:/照片/狗照片/ --folder 
```

---

## ❓ 常见问题

**Q: 报错 "找不到模型权重文件"？**
A: 确保 `checkpoints/best_mobilenet.pth` 或 `checkpoints/best_resnet50.pth` 存在。如果还没训练，先运行 `python main.py --epochs 10`。

**Q: 品种名是英文的，能翻译成中文吗？**
A: 目前返回的是英文品种名（如 "Golden Retriever"）。如果需要中文，可以让模块2负责人补充中英文对照表。

**Q: 识别速度慢怎么办？**
A: 默认用 MobileNetV3（快），一张图约 0.1 秒。如果选了 ResNet50，一张图约 0.3 秒但更准。
