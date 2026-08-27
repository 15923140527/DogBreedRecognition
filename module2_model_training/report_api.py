# =============================================================
# report_api.py  —  训练日志读取 + 图表生成 · 队友可直接调用的接口
# =============================================================
"""
═══════════════════════════════════════════════════════════════
  本文件为「前端/界面同学」提供可直接调用的接口。
  所有函数均已封装好，不需要了解内部实现。

  ★ 环境要求：conda activate pytorch（需 matplotlib, seaborn, numpy）

  ┌─────────────────────────────────────────────────────────┐
  │  ★★★  可直接调用的函数（按功能分类）  ★★★               │
  ├─────────────────────────────────────────────────────────┤
  │                                                         │
  │  📊 训练日志读取：                                       │
  │  ① load_training_log(model_name)                        │
  │     读取训练日志 → 返回 loss/acc 数组                    │
  │                                                         │
  │  ② load_evaluation_metrics(model_name)                  │
  │     读取测试集评估指标 → 返回 Accuracy/Precision/...     │
  │                                                         │
  │  ③ get_best_result(model_name)                          │
  │     获取最优结果摘要 → 返回最佳准确率/epoch/耗时         │
  │                                                         │
  │  📈 图表生成（自动保存 PNG）：                            │
  │  ④ plot_training_curve(model_name, save_path)           │
  │     绘制训练曲线图（Loss + Accuracy 双图）               │
  │                                                         │
  │  ⑤ plot_confusion_heatmap(model_name, save_path)        │
  │     绘制混淆矩阵热力图                                   │
  │                                                         │
  │  ⑥ plot_model_comparison(save_path)                     │
  │     绘制两模型性能对比柱状图                             │
  │                                                         │
  │  ⑦ plot_per_class_accuracy(model_name, save_path)       │
  │     绘制每个品种的识别准确率条形图                       │
  │                                                         │
  └─────────────────────────────────────────────────────────┘
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

# ── 绘图相关 ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── 中文字体 ──
plt.rcParams["font.family"]        = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ═══════════════════════════════════════════════════════════
#  📊 ① load_training_log — 读取训练日志
# ═══════════════════════════════════════════════════════════
def load_training_log(model_name: str = "mobilenet"):
    """
    ★ 函数名: load_training_log
    ★ 作用:   读取训练过程中每个 epoch 的 loss 和 accuracy 数据。

    参数:
        model_name : str — "mobilenet" 或 "resnet50"

    返回值:
        dict，包含以下字段：
        {
            "model_name":   "mobilenet",
            "epochs":       [1, 2, 3, ...],        # epoch 编号列表
            "train_loss":   [4.52, 3.89, ...],     # 每个 epoch 训练集 Loss
            "train_acc":    [0.12, 0.24, ...],     # 每个 epoch 训练集准确率
            "val_loss":     [3.98, 3.52, ...],     # 每个 epoch 验证集 Loss
            "val_acc":      [0.18, 0.31, ...],     # 每个 epoch 验证集准确率
            "best_val_acc": 0.7234,                # 最佳验证准确率
            "best_epoch":   8,                      # 最佳 epoch 编号
            "train_time_s": 3600.5,                 # 训练总耗时（秒）
        }

    调用示例:
        log = load_training_log("mobilenet")
        print(f"最佳准确率: {log['best_val_acc']:.2%}")
        print(f"训练了 {len(log['epochs'])} 个 epoch")
    """
    log_path = os.path.join(os.path.dirname(__file__), "logs",
                            f"history_{model_name}.json")
    if not os.path.exists(log_path):
        raise FileNotFoundError(
            f"找不到训练日志: {log_path}\n"
            f"请先运行训练: python main.py --models {model_name} --epochs 10"
        )

    with open(log_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 补充 epochs 列表，方便前端直接用
    data["epochs"] = list(range(1, len(data["train_loss"]) + 1))
    return data


# ═══════════════════════════════════════════════════════════
#  📊 ② load_evaluation_metrics — 读取测试集评估指标
# ═══════════════════════════════════════════════════════════
def load_evaluation_metrics(model_name: str = "mobilenet"):
    """
    ★ 函数名: load_evaluation_metrics
    ★ 作用:   读取模型在测试集上的最终评估结果。

    参数:
        model_name : str — "mobilenet" 或 "resnet50"

    返回值:
        dict，包含以下字段：
        {
            "model_name":  "mobilenet",
            "accuracy":    0.7234,    # 整体准确率
            "precision":   0.7102,    # 宏平均精确率
            "recall":      0.6988,    # 宏平均召回率
            "f1_score":    0.7044,    # 宏平均 F1 分数
            "num_classes": 136,       # 品种总数
            "confusion_matrix": [[...], ...]  # 混淆矩阵（136×136）
        }

    调用示例:
        metrics = load_evaluation_metrics("mobilenet")
        print(f"准确率: {metrics['accuracy']:.2%}")
        print(f"F1分数: {metrics['f1_score']:.2%}")
    """
    metrics_path = os.path.join(os.path.dirname(__file__), "logs",
                                f"metrics_{model_name}.json")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(
            f"找不到评估指标: {metrics_path}\n"
            f"请先运行评估: python main.py --eval_only --models {model_name}"
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════
#  📊 ③ get_best_result — 获取最优结果摘要
# ═══════════════════════════════════════════════════════════
def get_best_result(model_name: str = "mobilenet"):
    """
    ★ 函数名: get_best_result
    ★ 作用:   获取训练的最优结果摘要（给界面展示用的简短信息）。

    参数:
        model_name : str — "mobilenet" 或 "resnet50"

    返回值:
        dict，包含以下字段：
        {
            "model":         "MobileNetV3",
            "best_accuracy": 0.7234,
            "best_epoch":    8,
            "total_epochs":  10,
            "train_time":    "1h 0m 5s",
            "breeds":        136,
            "params":        "4.2M"
        }

    调用示例:
        result = get_best_result("mobilenet")
        print(f"模型: {result['model']}, 最佳准确率: {result['best_accuracy']:.1%}")
    """
    log = load_training_log(model_name)

    # 格式化耗时
    seconds = log.get("train_time_s", 0)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    time_str = f"{h}h {m}m {s}s" if h > 0 else f"{m}m {s}s"

    # 模型显示名
    model_display = {
        "mobilenet": "MobileNetV3-Large",
        "resnet50":  "ResNet50 + CBAM",
    }.get(model_name, model_name)

    # 参数量（百万）
    params_m = log.get("param_count", 0) / 1e6

    # 读取 metrics 获取品种数
    try:
        metrics = load_evaluation_metrics(model_name)
        num_breeds = metrics.get("num_classes", 0)
    except FileNotFoundError:
        num_breeds = 0

    return {
        "model":         model_display,
        "best_accuracy": log["best_val_acc"],
        "best_epoch":    log["best_epoch"],
        "total_epochs":  len(log["train_loss"]),
        "train_time":    time_str,
        "breeds":        num_breeds,
        "params":        f"{params_m:.1f}M",
    }


# ═══════════════════════════════════════════════════════════
#  📈 ④ plot_training_curve — 绘制训练曲线图
# ═══════════════════════════════════════════════════════════
def plot_training_curve(model_name: str = "mobilenet",
                         save_path: str = None):
    """
    ★ 函数名: plot_training_curve
    ★ 作用:   绘制训练过程中的 Loss 和 Accuracy 曲线（双子图），
             自动保存为 PNG 文件。

    参数:
        model_name : str  — "mobilenet" 或 "resnet50"
        save_path  : str  — （可选）保存路径，默认保存到 figures/ 目录

    返回值:
        save_path : str — 保存的 PNG 文件路径

    调用示例:
        path = plot_training_curve("mobilenet")
        print(f"曲线图已保存: {path}")
        # 前端可以直接用 <img src="{path}"> 展示
    """
    log = load_training_log(model_name)

    epochs = log["epochs"]
    color  = "#2980B9" if model_name == "mobilenet" else "#E74C3C"
    title  = "MobileNetV3-Large" if model_name == "mobilenet" else "ResNet50 + CBAM"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"训练曲线 — {title}", fontsize=14, fontweight="bold")

    # ── 左图：Loss ──
    ax = axes[0]
    ax.plot(epochs, log["train_loss"], color=color,    label="训练集 Loss", lw=2)
    ax.plot(epochs, log["val_loss"],   color="#27AE60", label="验证集 Loss",
            lw=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("损失曲线")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)

    # ── 右图：Accuracy ──
    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in log["train_acc"]],
            color=color, label="训练集 Acc", lw=2)
    ax.plot(epochs, [v * 100 for v in log["val_acc"]],
            color="#27AE60", label="验证集 Acc", lw=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("准确率曲线")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)

    # 标注最优点
    best_ep  = log["best_epoch"]
    best_acc = log["best_val_acc"] * 100
    if 1 <= best_ep <= len(epochs):
        ax.annotate(f"最优: {best_acc:.1f}%", xy=(best_ep, best_acc),
                    xytext=(best_ep + 1, best_acc - 10),
                    arrowprops=dict(arrowstyle="->", color="gray"),
                    fontsize=9, color="gray")

    plt.tight_layout()

    if save_path is None:
        os.makedirs(os.path.join(os.path.dirname(__file__), "outputs", "figures"),
                    exist_ok=True)
        save_path = os.path.join(os.path.dirname(__file__), "outputs", "figures",
                                 f"training_curve_{model_name}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[report_api] 训练曲线图已保存 → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════
#  📈 ⑤ plot_confusion_heatmap — 绘制混淆矩阵
# ═══════════════════════════════════════════════════════════
def plot_confusion_heatmap(model_name: str = "mobilenet",
                            save_path: str = None,
                            top_n: int = 30):
    """
    ★ 函数名: plot_confusion_heatmap
    ★ 作用:   绘制混淆矩阵热力图（136类自动展示为总览图 + Top-N 品种）。
             自动保存为 PNG 文件。

    参数:
        model_name : str  — "mobilenet" 或 "resnet50"
        save_path  : str  — （可选）保存路径
        top_n      : int  — 展示识别率最高/最低的前 N 个品种（默认 30）

    返回值:
        saved_files : list — 保存的 PNG 文件路径列表（可能生成多张图）

    调用示例:
        files = plot_confusion_heatmap("mobilenet")
        for f in files:
            print(f"混淆矩阵图: {f}")
    """
    metrics = load_evaluation_metrics(model_name)
    cm = np.array(metrics["confusion_matrix"])
    n_classes = metrics["num_classes"]

    # 加载品种名
    map_path = os.path.join(os.path.dirname(__file__), "class_map.json")
    with open(map_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)["class_names"]

    title = "MobileNetV3-Large" if model_name == "mobilenet" else "ResNet50 + CBAM"
    saved = []

    out_dir = os.path.dirname(save_path) if save_path else os.path.join(
        os.path.dirname(__file__), "outputs", "figures")
    os.makedirs(out_dir, exist_ok=True)

    # ── 图1：混淆矩阵总览（缩略版，适合界面展示）──
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig1, ax1 = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, cmap="Blues", ax=ax1,
                xticklabels=False, yticklabels=False,
                cbar_kws={"shrink": 0.6})
    ax1.set_xlabel("预测类别", fontsize=10)
    ax1.set_ylabel("真实类别", fontsize=10)
    ax1.set_title(f"混淆矩阵总览（{title}，{n_classes} 个品种）",
                  fontsize=12, fontweight="bold")
    plt.tight_layout()
    path1 = save_path or os.path.join(out_dir, f"confusion_{model_name}_overview.png")
    fig1.savefig(path1, dpi=120, bbox_inches="tight")
    plt.close(fig1)
    saved.append(path1)

    # ── 图2：每类 Recall 条形图 ──
    per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-9)
    sorted_idx = np.argsort(per_class_recall)
    worst_idx = sorted_idx[:top_n]
    best_idx  = sorted_idx[-top_n:][::-1]

    fig2, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig2.suptitle(f"各品种识别率（{title}，共 {n_classes} 类）",
                  fontsize=13, fontweight="bold")

    for ax, idxs, sub_title, color in [
        (axes[0], worst_idx, f"识别率最低的 {top_n} 个品种", "#E74C3C"),
        (axes[1], best_idx,  f"识别率最高的 {top_n} 个品种", "#27AE60"),
    ]:
        names  = [class_names[i] for i in idxs]
        values = [per_class_recall[i] * 100 for i in idxs]
        y_pos  = np.arange(len(names))
        bars = ax.barh(y_pos, values, color=color, alpha=0.75)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8)
        ax.set_xlabel("Recall (%)", fontsize=10)
        ax.set_xlim(0, 110)
        ax.set_title(sub_title, fontsize=11)
        ax.grid(axis="x", alpha=0.3)
        for bar, val in zip(bars, values):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=7)

    plt.tight_layout()
    path2 = os.path.join(out_dir, f"per_class_recall_{model_name}.png")
    fig2.savefig(path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    saved.append(path2)

    print(f"[report_api] 混淆矩阵图已保存 → {path1}")
    print(f"[report_api] 各类识别率图已保存 → {path2}")
    return saved


# ═══════════════════════════════════════════════════════════
#  📈 ⑥ plot_model_comparison — 两模型性能对比柱状图
# ═══════════════════════════════════════════════════════════
def plot_model_comparison(save_path: str = None):
    """
    ★ 函数名: plot_model_comparison
    ★ 作用:   将两个模型（MobileNetV3 vs ResNet50+CBAM）的
             Accuracy/Precision/Recall/F1 绘制为对比柱状图。

    参数:
        save_path : str — （可选）保存路径

    返回值:
        save_path : str — 保存的 PNG 文件路径
        （如果只有一个模型的指标，返回 None）

    调用示例:
        path = plot_model_comparison()
        if path:
            print(f"对比图已保存: {path}")
    """
    metrics_list = []
    for name in ["mobilenet", "resnet50"]:
        try:
            m = load_evaluation_metrics(name)
            metrics_list.append(m)
        except FileNotFoundError:
            pass

    if len(metrics_list) < 2:
        print("[report_api] 需要两个模型的评估指标才能生成对比图，跳过。")
        return None

    model_names   = [m["model_name"].upper() for m in metrics_list]
    metric_keys   = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors        = ["#2980B9", "#E74C3C"]  # 蓝=MNet, 红=RNet

    x     = np.arange(len(metric_keys))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (m, c) in enumerate(zip(metrics_list, colors)):
        vals = [m[k] * 100 for k in metric_keys]
        bars = ax.bar(x + i * width - width / 2, vals, width,
                      label=m["model_name"].upper(), color=c,
                      alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("分数 (%)", fontsize=11)
    n_cls = metrics_list[0].get("num_classes", 0)
    ax.set_title(f"两种模型性能对比（测试集，{n_cls} 个品种）",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path is None:
        os.makedirs(os.path.join(os.path.dirname(__file__), "outputs", "figures"),
                    exist_ok=True)
        save_path = os.path.join(os.path.dirname(__file__), "outputs", "figures",
                                 "model_comparison.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[report_api] 模型对比图已保存 → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════
#  📈 ⑦ plot_per_class_accuracy — 每个品种识别率条形图
# ═══════════════════════════════════════════════════════════
def plot_per_class_accuracy(model_name: str = "mobilenet",
                             save_path: str = None,
                             show_all: bool = False):
    """
    ★ 函数名: plot_per_class_accuracy
    ★ 作用:   绘制每个品种的识别准确率（Recall）条形图。
             默认展示识别率最低的 30 个品种（方便针对性改进）。

    参数:
        model_name : str  — "mobilenet" 或 "resnet50"
        save_path  : str  — （可选）保存路径
        show_all   : bool — 是否展示全部 136 个品种（默认 False，只展示 30 个）

    返回值:
        save_path : str — 保存的 PNG 文件路径

    调用示例:
        path = plot_per_class_accuracy("mobilenet")
        print(f"各类别识别率图: {path}")
    """
    metrics = load_evaluation_metrics(model_name)
    cm = np.array(metrics["confusion_matrix"])

    # 计算每类 recall
    per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-9)

    # 加载品种名
    map_path = os.path.join(os.path.dirname(__file__), "class_map.json")
    with open(map_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)["class_names"]

    title = "MobileNetV3-Large" if model_name == "mobilenet" else "ResNet50 + CBAM"
    n_show = len(class_names) if show_all else 30

    sorted_idx = np.argsort(per_class_recall)
    show_idx   = sorted_idx[:n_show]

    names  = [class_names[i] for i in show_idx]
    values = [per_class_recall[i] * 100 for i in show_idx]

    fig, ax = plt.subplots(figsize=(10, max(8, n_show * 0.28)))
    y_pos = np.arange(len(names))
    bars  = ax.barh(y_pos, values, color="#2980B9" if model_name == "mobilenet" else "#E74C3C",
                    alpha=0.75)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel("Recall (%)", fontsize=10)
    ax.set_xlim(0, 110)
    ax.set_title(f"各品种识别率（{title}，展示 {n_show}/{len(class_names)} 类）",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=7)
    ax.invert_yaxis()

    plt.tight_layout()

    if save_path is None:
        os.makedirs(os.path.join(os.path.dirname(__file__), "outputs", "figures"),
                    exist_ok=True)
        save_path = os.path.join(os.path.dirname(__file__), "outputs", "figures",
                                 f"per_class_recall_{model_name}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[report_api] 各类别识别率图已保存 → {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════
#  快捷入口：一键生成所有图表
# ═══════════════════════════════════════════════════════════
def generate_all_charts():
    """
    ★ 函数名: generate_all_charts
    ★ 作用:   一键生成所有图表（训练曲线 + 混淆矩阵 + 对比图）。
             适合队友直接调用，不需要一个一个调用上面的函数。

    参数: 无

    返回值:
        files : dict — 所有生成的文件路径
            {
                "mobilenet_curve":      "path/to/training_curve_mobilenet.png",
                "resnet50_curve":       "path/to/training_curve_resnet50.png",
                "mobilenet_confusion":  ["path1", "path2"],
                "resnet50_confusion":   ["path1", "path2"],
                "comparison":           "path/to/model_comparison.png",
            }

    调用示例:
        files = generate_all_charts()
        # 前端遍历 files 展示所有图表
    """
    print("\n" + "=" * 50)
    print("  开始生成所有评估图表...")
    print("=" * 50)

    files = {}

    # 训练曲线
    for name in ["mobilenet", "resnet50"]:
        try:
            files[f"{name}_curve"] = plot_training_curve(name)
        except FileNotFoundError as e:
            print(f"  [跳过] {e}")

    # 混淆矩阵
    for name in ["mobilenet", "resnet50"]:
        try:
            files[f"{name}_confusion"] = plot_confusion_heatmap(name)
        except FileNotFoundError as e:
            print(f"  [跳过] {e}")

    # 模型对比
    comp = plot_model_comparison()
    if comp:
        files["comparison"] = comp

    print("\n" + "=" * 50)
    print("  所有图表生成完毕！")
    print("=" * 50)
    for key, val in files.items():
        print(f"  {key}: {val}")

    return files


# ═══════════════════════════════════════════════════════════
#  命令行入口
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    """
    命令行使用方式：

    # 查看训练日志
    python report_api.py --log mobilenet

    # 查看评估指标
    python report_api.py --metrics mobilenet

    # 查看最优结果摘要
    python report_api.py --best mobilenet

    # 生成训练曲线图
    python report_api.py --curve mobilenet

    # 生成混淆矩阵
    python report_api.py --confusion mobilenet

    # 生成两模型对比图
    python report_api.py --comparison

    # 一键生成所有图表
    python report_api.py --all
    """
    import argparse

    parser = argparse.ArgumentParser(description="犬博士 · 训练日志 & 图表生成")
    parser.add_argument("--log",      help="查看训练日志 (mobilenet/resnet50)")
    parser.add_argument("--metrics",  help="查看评估指标 (mobilenet/resnet50)")
    parser.add_argument("--best",     help="查看最优结果摘要 (mobilenet/resnet50)")
    parser.add_argument("--curve",    help="生成训练曲线图 (mobilenet/resnet50)")
    parser.add_argument("--confusion", help="生成混淆矩阵 (mobilenet/resnet50)")
    parser.add_argument("--comparison", action="store_true", help="生成两模型对比图")
    parser.add_argument("--all",      action="store_true", help="一键生成所有图表")
    args = parser.parse_args()

    if args.log:
        data = load_training_log(args.log)
        print(json.dumps({k: v for k, v in data.items()
                          if k not in ("train_loss", "train_acc",
                                       "val_loss", "val_acc")},
                         ensure_ascii=False, indent=2))
        print(f"\nepochs: {data['epochs']}")
        print(f"train_loss: {data['train_loss']}")
        print(f"val_acc: {data['val_acc']}")

    elif args.metrics:
        data = load_evaluation_metrics(args.metrics)
        printable = dict(data)
        printable.pop("confusion_matrix", None)
        print(json.dumps(printable, ensure_ascii=False, indent=2))

    elif args.best:
        data = get_best_result(args.best)
        print(json.dumps(data, ensure_ascii=False, indent=2))

    elif args.curve:
        plot_training_curve(args.curve)

    elif args.confusion:
        plot_confusion_heatmap(args.confusion)

    elif args.comparison:
        plot_model_comparison()

    elif args.all:
        generate_all_charts()

    else:
        parser.print_help()
