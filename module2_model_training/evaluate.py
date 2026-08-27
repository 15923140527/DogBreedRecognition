# =============================================================
# evaluate.py  —  模块2：模型评估与可视化
#   - 测试集推理
#   - Accuracy / Precision / Recall / F1-score
#   - 混淆矩阵热力图（100+ 类时自动改为 Top-N 错误分析）
#   - 训练曲线图（loss & acc）
#   - 两模型性能对比图
# （已更新：适配动态类别数，支持 100+ 品种的可视化）
# =============================================================
import os
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # 无 GUI 后端，可在无桌面环境运行
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

import config
from dataset import get_dataloaders
from models import build_model

# ── 中文字体配置（Windows 使用 SimHei，防止乱码）──
plt.rcParams["font.family"]        = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    "resnet50":  "#E74C3C",   # 红
    "mobilenet": "#2980B9",   # 蓝
    "val":       "#27AE60",   # 绿（用于 val 曲线）
}


# ─────────────────────────────────────────
#  加载已保存的最优权重
# ─────────────────────────────────────────
def load_best_model(model_name: str) -> torch.nn.Module:
    ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"best_{model_name}.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到检查点: {ckpt_path}，请先运行训练。")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # 从检查点读取 num_classes（兼容不同类别数的权重）
    num_classes = ckpt.get("num_classes", config.NUM_CLASSES)
    model = build_model(model_name, num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    print(f"已加载 {model_name} 最优权重  (epoch={ckpt['epoch']}, "
          f"val_acc={ckpt['val_acc']:.4f}, num_classes={num_classes})")
    return model


# ─────────────────────────────────────────
#  在测试集上推理，返回指标字典
# ─────────────────────────────────────────
def evaluate_on_test(model_name: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataloaders, class_names, _ = get_dataloaders()
    model = load_best_model(model_name).to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloaders["test"]:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    report = classification_report(all_labels, all_preds,
                                   target_names=class_names, zero_division=0)

    metrics = {
        "model_name": model_name,
        "accuracy":   round(acc, 4),
        "precision":  round(prec, 4),
        "recall":     round(rec, 4),
        "f1_score":   round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "num_classes": len(class_names),
    }

    print(f"\n{'='*60}")
    print(f"[{model_name.upper()}] 测试集评估结果（{len(class_names)} 个品种）")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall   : {rec:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"\n分类报告（Top/Bottom 10 类）:")
    # 只打印前 20 行避免刷屏
    report_lines = report.strip().split("\n")
    print("\n".join(report_lines[:22]))
    if len(report_lines) > 22:
        print(f"  ... （共 {len(class_names)} 类，报告已截断）")

    # 保存指标 JSON
    out_path = os.path.join(config.LOG_DIR, f"metrics_{model_name}.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        tmp = dict(metrics)
        tmp.pop("classification_report")
        json.dump(tmp, fp, ensure_ascii=False, indent=2)

    # 保存完整分类报告
    report_path = os.path.join(config.LOG_DIR, f"report_{model_name}.txt")
    with open(report_path, "w", encoding="utf-8") as fp:
        fp.write(report)
    print(f"完整分类报告已保存 → {report_path}")

    return metrics


# ─────────────────────────────────────────
#  绘图：混淆矩阵（适配多类别）
#  - 类别数 ≤ 30：绘制完整热力图
#  - 类别数 > 30：绘制"每类 Recall 条形图"和"Top-20 混淆类对"
# ─────────────────────────────────────────
def plot_confusion_matrix(metrics: dict, class_names: list):
    model_name = metrics["model_name"]
    cm = np.array(metrics["confusion_matrix"])
    n_classes = len(class_names)

    if n_classes <= 30:
        # ── 标准热力图 ──
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fig, ax = plt.subplots(figsize=(max(8, n_classes * 0.4),
                                        max(6, n_classes * 0.35)))
        sns.heatmap(
            cm_norm, annot=(n_classes <= 15), fmt=".2%",
            xticklabels=class_names, yticklabels=class_names,
            cmap="Blues", ax=ax,
            linewidths=0.3, linecolor="white",
            annot_kws={"size": 8},
        )
        ax.set_xlabel("预测类别", fontsize=10)
        ax.set_ylabel("真实类别", fontsize=10)
        ax.set_title(f"混淆矩阵（{model_name.upper()}）", fontsize=12, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=7)
        plt.yticks(rotation=0,  fontsize=7)
        plt.tight_layout()

        save_path = os.path.join(config.FIGURE_DIR, f"confusion_matrix_{model_name}.png")
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"混淆矩阵热力图已保存 → {save_path}")

    else:
        # ── 类别数多：改绘 "各类别 Recall 条形图" ──
        # 计算每类 recall
        per_class_recall = np.diag(cm) / (cm.sum(axis=1) + 1e-9)

        # 按 recall 升序排列，取最差的 30 类和最好的 30 类
        sorted_idx = np.argsort(per_class_recall)
        bottom30_idx = sorted_idx[:30]
        top30_idx    = sorted_idx[-30:][::-1]

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.suptitle(f"各品种识别率（{model_name.upper()}，共 {n_classes} 类）",
                     fontsize=13, fontweight="bold")

        for ax, idxs, title, color in [
            (axes[0], bottom30_idx, "识别率最低的 30 个品种", "#E74C3C"),
            (axes[1], top30_idx,    "识别率最高的 30 个品种", "#27AE60"),
        ]:
            names  = [class_names[i] for i in idxs]
            values = [per_class_recall[i] * 100 for i in idxs]
            y_pos  = np.arange(len(names))
            bars = ax.barh(y_pos, values, color=color, alpha=0.75)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names, fontsize=8)
            ax.set_xlabel("Recall (%)", fontsize=10)
            ax.set_xlim(0, 110)
            ax.set_title(title, fontsize=11)
            ax.grid(axis="x", alpha=0.3)
            for bar, val in zip(bars, values):
                ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                        f"{val:.1f}%", va="center", fontsize=7)

        plt.tight_layout()
        save_path = os.path.join(config.FIGURE_DIR, f"per_class_recall_{model_name}.png")
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"各类别识别率图已保存 → {save_path}")

        # ── 另绘全局混淆矩阵（缩略版，不标注数字，用于视觉展示）──
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fig2, ax2 = plt.subplots(figsize=(14, 12))
        sns.heatmap(cm_norm, cmap="Blues", ax=ax2,
                    xticklabels=False, yticklabels=False,
                    cbar_kws={"shrink": 0.6})
        ax2.set_xlabel("预测类别", fontsize=10)
        ax2.set_ylabel("真实类别", fontsize=10)
        ax2.set_title(f"混淆矩阵总览（{model_name.upper()}，{n_classes}×{n_classes}）",
                      fontsize=12, fontweight="bold")
        plt.tight_layout()
        save_path2 = os.path.join(config.FIGURE_DIR, f"confusion_matrix_{model_name}.png")
        fig2.savefig(save_path2, dpi=120, bbox_inches="tight")
        plt.close(fig2)
        print(f"混淆矩阵总览图已保存 → {save_path2}")


# ─────────────────────────────────────────
#  绘图：训练/验证损失与准确率曲线
# ─────────────────────────────────────────
def plot_training_curves(history: dict):
    model_name = history["model_name"]
    epochs = list(range(1, len(history["train_loss"]) + 1))
    color  = COLORS.get(model_name, "#555555")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(f"训练曲线 — {model_name.upper()}", fontsize=14, fontweight="bold")

    # ── Loss ──
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=color,    label="训练集 Loss", lw=2)
    ax.plot(epochs, history["val_loss"],   color=COLORS["val"], label="验证集 Loss",
            lw=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("损失曲线")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(alpha=0.3)

    # ── Accuracy ──
    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in history["train_acc"]],
            color=color, label="训练集 Acc", lw=2)
    ax.plot(epochs, [v * 100 for v in history["val_acc"]],
            color=COLORS["val"], label="验证集 Acc", lw=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("准确率曲线")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)

    # 标注最优验证 acc
    best_ep  = history["best_epoch"]
    best_acc = history["best_val_acc"] * 100
    if 1 <= best_ep <= len(epochs):
        ax.annotate(
            f"最优: {best_acc:.1f}%",
            xy=(best_ep, best_acc),
            xytext=(best_ep + max(len(epochs) // 10, 1), best_acc - 8),
            arrowprops=dict(arrowstyle="->", color="gray"),
            fontsize=9, color="gray",
        )

    plt.tight_layout()
    save_path = os.path.join(config.FIGURE_DIR, f"training_curve_{model_name}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存 → {save_path}")


# ─────────────────────────────────────────
#  绘图：两模型性能对比柱状图
# ─────────────────────────────────────────
def plot_model_comparison(metrics_list: list):
    if len(metrics_list) < 2:
        print("对比图需要至少两个模型的评估结果，跳过。")
        return

    model_names   = [m["model_name"].upper() for m in metrics_list]
    metric_keys   = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    x        = np.arange(len(metric_keys))
    width    = 0.35
    color_list = [COLORS.get(m["model_name"], "#888") for m in metrics_list]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for i, (m, c) in enumerate(zip(metrics_list, color_list)):
        vals  = [m[k] * 100 for k in metric_keys]
        bars  = ax.bar(x + i * width - width / 2, vals, width,
                       label=m["model_name"].upper(), color=c,
                       alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylabel("分数 (%)", fontsize=11)
    n_cls = metrics_list[0].get("num_classes", config.NUM_CLASSES)
    ax.set_title(f"两种模型性能对比（测试集，{n_cls} 个品种）",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.FIGURE_DIR, "model_comparison.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"模型对比图已保存 → {save_path}")


# ─────────────────────────────────────────
#  综合评估入口（供 main.py 调用）
# ─────────────────────────────────────────
def run_full_evaluation(histories: list) -> list:
    """
    对所有已训练模型做完整评估 + 可视化。
    histories: list of history dicts (由 train.py 返回)
    返回所有模型的 metrics 列表。
    """
    _, class_names, _ = get_dataloaders()
    all_metrics = []

    for history in histories:
        model_name = history["model_name"]
        print(f"\n{'─'*45}")
        print(f"开始评估: {model_name.upper()}")

        # 评估
        metrics = evaluate_on_test(model_name)
        all_metrics.append(metrics)

        # 混淆矩阵（自动适配类别数）
        plot_confusion_matrix(metrics, class_names)

        # 训练曲线
        plot_training_curves(history)

    # 两模型对比
    if len(all_metrics) >= 2:
        plot_model_comparison(all_metrics)

    return all_metrics


# ─── 调试 ───
if __name__ == "__main__":
    # 假设两个模型都已训练完毕，从日志读取历史
    histories = []
    for name in config.MODELS_TO_TRAIN:
        p = os.path.join(config.LOG_DIR, f"history_{name}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                histories.append(json.load(f))
    if histories:
        run_full_evaluation(histories)
    else:
        print("未找到训练历史文件，请先运行 train.py 或 main.py")
