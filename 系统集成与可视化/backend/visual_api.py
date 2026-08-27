import os
import json
import random
import matplotlib.pyplot as plt
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageEnhance
from io import BytesIO
import subprocess
import threading


# ==================== 全局路径配置 ====================
BASE_PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN_MODULE_ROOT = os.path.join(BASE_PROJECT, "module2_model_training")
CLASS2IDX_PATH = os.path.join(TRAIN_MODULE_ROOT, "class_to_idx.json")
CLASS_MAP_PATH = os.path.join(TRAIN_MODULE_ROOT, "class_map.json")
TRAIN_LOG_DIR = os.path.join(TRAIN_MODULE_ROOT, "logs")
os.makedirs(TRAIN_LOG_DIR, exist_ok=True)

# matplotlib 兼容tk设置
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.switch_backend("Agg")

# ==================== 原有：数据集样本柱状图函数 ====================
JSON_DIR = os.path.join(BASE_PROJECT, "preprocessed_json")
IMG_DIR = os.path.join(BASE_PROJECT, "preprocessed_dog_img")

def get_all_breed_stat():
    breed_list = []
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
    for fname in json_files:
        j_path = os.path.join(JSON_DIR, fname)
        try:
            with open(j_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                breed = data["breeds"][0].strip()
                breed_list.append(breed)
        except Exception:
            continue
    cnt = Counter(breed_list)
    sorted_breed = sorted(cnt.items(), key=lambda x: x[1], reverse=True)
    return sorted_breed

def draw_breed_distribution(top_n=25):
    breed_data = get_all_breed_stat()
    top_data = breed_data[:top_n]
    names = [x[0] for x in top_data]
    nums = [x[1] for x in top_data]

    fig, ax = plt.subplots(figsize=(14, 7), dpi=120)
    ax.bar(range(len(names)), nums, color="#4472C4")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("犬种名称")
    ax.set_ylabel("样本数量")
    ax.set_title(f"犬种样本数量分布（样本最多前{top_n}个品种）")
    plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf

# ==================== 模型日志读取、绘图函数 ====================
def load_training_log(model_name="resnet50"):
    """读取history_xxx.json 训练loss、acc"""
    log_path = os.path.join(TRAIN_LOG_DIR, f"history_{model_name}.json")
    with open(log_path, "r", encoding="utf-8") as f:
        log_data = json.load(f)
    train_loss = log_data["train_loss"]
    train_acc = log_data["train_acc"]
    val_loss = log_data["val_loss"]
    val_acc = log_data["val_acc"]
    return train_loss, train_acc, val_loss, val_acc

def load_evaluation_metrics(model_name="resnet50"):
    """读取metrics_xxx.json 评估指标+混淆矩阵"""
    metric_path = os.path.join(TRAIN_LOG_DIR, f"metrics_{model_name}.json")
    with open(metric_path, "r", encoding="utf-8") as f:
        metric = json.load(f)
    acc = metric["accuracy"]
    precision = metric["precision"]
    recall = metric["recall"]
    f1 = metric["f1"]
    confusion_mat = np.array(metric["confusion_matrix"])
    return acc, precision, recall, f1, confusion_mat

def plot_training_curve(model_name="resnet50"):
    """绘制损失&精度曲线，返回内存图片流"""
    train_loss, train_acc, val_loss, val_acc = load_training_log(model_name)
    epochs = list(range(1, len(train_loss)+1))
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8.2, 7.5), dpi=110)

    ax1.plot(epochs, train_loss, label="Train Loss", color="#2f7fd1")
    ax1.plot(epochs, val_loss, label="Val Loss", color="#e64747")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{model_name} 训练 & 验证损失变化")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, train_acc, label="Train Acc", color="#2f7fd1")
    ax2.plot(epochs, val_acc, label="Val Acc", color="#e64747")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{model_name} 训练 & 验证准确率变化")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf



def plot_confusion_heatmap(model_name: str = "resnet50") -> Image.Image:
    """
    绘制混淆矩阵热力图，键名匹配真实json字段：f1_score 而非 f1
    :param model_name: 模型名称 resnet50 / mobilenet
    :return: PIL图像对象，供GUI展示
    """
    # 自动定位项目根目录，适配前后端分离结构
    current_file = os.path.abspath(__file__)
    backend_dir = os.path.dirname(current_file)
    integrate_dir = os.path.dirname(backend_dir)
    project_root = os.path.dirname(integrate_dir)

    json_path = os.path.join(
        project_root,
        "module2_model_training",
        "logs",
        f"metrics_{model_name}.json"
    )

    # 读取json数据
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 读取正确字段名
    cm = np.array(data["confusion_matrix"])
    acc = data["accuracy"]
    prec = data["precision"]
    rec = data["recall"]
    f1 = data["f1_score"]  # 修正：使用正确键名 f1_score

    # 解决Matplotlib中文乱码
    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

    # 填充每个格子数字
    thresh = cm.max() / 2.0
    n_row, n_col = cm.shape
    for i in range(n_row):
        for j in range(n_col):
            text_color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, cm[i, j], ha="center", va="center", color=text_color)

    # 标题附带评估指标
    title_text = f"{model_name} 混淆矩阵\n准确率:{acc:.3f} 精确率:{prec:.3f} 召回率:{rec:.3f} F1分数:{f1:.3f}"
    ax.set_title(title_text, pad=12)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    fig.colorbar(im, ax=ax)

    # 内存生成图片，不生成本地文件
    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    img = Image.open(buf)

    # 关闭画布，防止多次点击内存堆积
    plt.close(fig)
    return img

# ==================== 开始训练启动函数（子线程，防止界面卡死） ====================
def train_model_thread():
    train_script = os.path.join(TRAIN_MODULE_ROOT, "train.py")
    proc = subprocess.Popen(
        ["python", train_script],
        cwd=TRAIN_MODULE_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    # 控制台实时打印训练输出
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            print(line.strip())
    err = proc.stderr.read()
    if err:
        print("训练报错信息：", err)

def start_model_train():
    t = threading.Thread(target=train_model_thread, daemon=True)
    t.start()