# =============================================================
# effect_analysis.py  —  犬博士 · 多场景识别效果分析
# =============================================================
"""
对狗狗图片进行多场景（正常/遮挡/低光照/复杂背景）识别效果分析，
并生成对比图表。

用法：
    from effect_analysis import analyze, show_training_info, generate_charts

    # 场景分析（输出图表 + JSON）
    results, chart = analyze("dog.jpg", predict_fn, model_name="resnet50",
                              output_dir="./out")

    # 训练信息（纯文本）
    show_training_info(module2_dir="...")

    # 训练图表
    generate_charts(module2_dir="...", output_dir="./out")
"""

import os
import sys
import json
import time
from typing import Callable, Dict, Tuple, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# ── 强制中文字体（SimHei 绝对路径）──
_FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"
if os.path.exists(_FONT_PATH):
    fm.fontManager.addfont(_FONT_PATH)
_FONT_PROP = fm.FontProperties(fname=_FONT_PATH) if os.path.exists(_FONT_PATH) else None

from image_input import load_image, SCENARIOS, LABELS, LABELS_CN


# ═══════════════════════════════════════════════════════════
#  多场景分析
# ═══════════════════════════════════════════════════════════

def analyze(image_path: str,
            predict_fn: Callable[[str], Tuple[str, float]],
            model_name: str = "resnet50",
            output_dir: str = "./analysis_results") -> Tuple[Dict, str]:
    """对一张图片进行 4 种场景的识别分析。

    Args:
        image_path:  待分析的狗狗图片路径
        predict_fn:  识别函数 func(image_path) -> (breed, confidence)
        model_name:  模型名称（用于图表标题）
        output_dir:  输出目录

    Returns:
        (results_dict, chart_path)
        results_dict: {"正常": {...}, "遮挡": {...}, ...}
        chart_path:   对比图表 PNG 路径
    """
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    original = load_image(image_path)

    results = {}
    scenario_images = {}

    print(f"\n{'='*60}")
    print(f"  多场景识别分析")
    print(f"  模型: {model_name.upper()}")
    print(f"  图片: {image_path}")
    print(f"{'='*60}")

    for name, transform_fn in SCENARIOS.items():
        img = transform_fn(original)
        scenario_images[name] = img

        # 保存临时图片供识别
        tmp_path = os.path.join(output_dir, f"_tmp_{LABELS[name]}.png")
        img.save(tmp_path)

        t0 = time.time()
        try:
            breed, conf = predict_fn(tmp_path)
            elapsed = time.time() - t0
        except Exception as e:
            breed, conf, elapsed = "ERROR", 0, 0
            print(f"  [{name}] 识别失败: {e}")

        results[name] = {
            "breed": breed,
            "confidence": round(conf, 4),
            "time_ms": round(elapsed * 1000, 1),
        }

        status = "✓" if conf > 0.5 else ("△" if conf > 0.2 else "✗")
        bar = "█" * int(conf * 20)
        print(f"  [{status}] {name:<6s}  {breed:<30s}  "
              f"{conf:.2%}  {bar}  ({elapsed*1000:.0f}ms)")

        # 清理临时文件
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    # 生成图表
    chart_path = _plot_chart(results, scenario_images, model_name, output_dir)
    return results, chart_path


# ═══════════════════════════════════════════════════════════
#  图表绘制
# ═══════════════════════════════════════════════════════════

def _plot_chart(results: Dict, images: Dict, model_name: str,
                output_dir: str) -> str:
    """绘制 4 场景对比图（缩略图 + 柱状图 + 饼图）。"""
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(f"多场景鲁棒性分析 — {model_name.upper()}",
                 fontsize=15, fontweight="bold", y=0.98,
                 fontproperties=_FONT_PROP)

    scenario_names = list(SCENARIOS.keys())
    cn_names = [LABELS_CN[n] for n in scenario_names]
    colors = ["#27AE60", "#E74C3C", "#2980B9", "#F39C12"]

    # ── 上排：4 个场景缩略图 ──
    for i, name in enumerate(scenario_names):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.imshow(images[name])
        ax.set_title(cn_names[i], fontsize=11, fontweight="bold",
                     color=colors[i], fontproperties=_FONT_PROP)
        ax.axis("off")

        r = results[name]
        ax.text(0.5, -0.12,
                f"{r['breed']}\n{r['confidence']:.1%}",
                transform=ax.transAxes, ha="center", fontsize=9,
                color=colors[i], fontweight="bold")

    # ── 下排左：置信度柱状图 ──
    ax_bar = fig.add_subplot(2, 2, 3)
    confs = [results[n]["confidence"] * 100 for n in scenario_names]
    bars = ax_bar.bar(cn_names, confs, color=colors, alpha=0.8,
                      edgecolor="white", linewidth=1.2)
    ax_bar.axhline(y=50, color="gray", linestyle="--", alpha=0.5,
                   label="50% 阈值")
    ax_bar.set_ylabel("置信度 (%)", fontsize=11, fontproperties=_FONT_PROP)
    ax_bar.set_ylim(0, 110)
    ax_bar.set_title("各场景置信度对比", fontsize=12, fontweight="bold",
                     fontproperties=_FONT_PROP)
    ax_bar.legend(fontsize=9, prop=_FONT_PROP)
    ax_bar.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, confs):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # x 轴刻度也设置中文字体
    ax_bar.set_xticks(range(len(cn_names)))
    ax_bar.set_xticklabels(cn_names, fontproperties=_FONT_PROP)

    # ── 下排右：品种一致性 ──
    ax_pie = fig.add_subplot(2, 2, 4)
    from collections import Counter
    breeds = [results[n]["breed"] for n in scenario_names]
    breed_counts = Counter(breeds)

    labels = []
    sizes = []
    pie_colors = []
    for b in scenario_names:
        br = results[b]["breed"]
        if br not in labels:
            labels.append(br)
            sizes.append(breed_counts[br])
            idx = scenario_names.index(b)
            pie_colors.append(colors[idx])

    ax_pie.pie(sizes, labels=labels, colors=pie_colors,
               autopct="%1.0f%%", startangle=90,
               textprops={"fontsize": 9})
    ax_pie.set_title("品种预测一致性",
                     fontsize=12, fontweight="bold",
                     fontproperties=_FONT_PROP)

    # 分析文字
    normal_breed = results["正常"]["breed"]
    consistent = all(results[n]["breed"] == normal_breed
                     for n in scenario_names)
    normal_conf = results["正常"]["confidence"]
    avg_conf = np.mean([results[n]["confidence"]
                        for n in scenario_names[1:]])
    drop = (normal_conf - avg_conf) / normal_conf * 100 if normal_conf > 0 else 0

    analysis_text = (
        f"正常置信度: {normal_conf:.1%}\n"
        f"干扰后均值: {avg_conf:.1%}\n"
        f"置信度下降: {drop:.1f}%\n"
        f"品种一致: {'是' if consistent else '否'}"
    )
    fig.text(0.02, 0.02, analysis_text, fontsize=10,
             fontproperties=_FONT_PROP,
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 0.94])

    chart_path = os.path.join(output_dir, "scenario_analysis.png")
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[图表] 场景对比图已保存 → {chart_path}")

    return chart_path


# ═══════════════════════════════════════════════════════════
#  训练信息（纯文本）
# ═══════════════════════════════════════════════════════════

def show_training_info(module2_dir: str):
    """文本展示两个模型的训练日志和评估指标。"""
    if module2_dir not in sys.path:
        sys.path.insert(0, module2_dir)
    from report_api import get_best_result, load_evaluation_metrics

    print("\n" + "=" * 60)
    print("  模块二 · 模型训练信息")
    print("=" * 60)

    for model_key, display in [("mobilenet", "MobileNetV3-Large"),
                                ("resnet50", "ResNet50 + CBAM")]:
        print(f"\n{'─' * 50}")
        print(f"  {display} ({model_key})")

        try:
            best = get_best_result(model_key)
            print(f"     最佳验证准确率: {best['best_accuracy']:.2%}")
            print(f"     最佳 Epoch:     {best['best_epoch']} / "
                  f"{best['total_epochs']}")
            print(f"     训练耗时:       {best['train_time']}")
            print(f"     品种数:         {best['breeds']}")
            print(f"     参数量:         {best['params']}")
        except Exception as e:
            print(f"     [跳过] 无法读取训练日志: {e}")

        try:
            metrics = load_evaluation_metrics(model_key)
            print(f"     ── 测试集评估 ──")
            print(f"     Accuracy:  {metrics['accuracy']:.2%}")
            print(f"     Precision: {metrics['precision']:.2%}")
            print(f"     Recall:    {metrics['recall']:.2%}")
            print(f"     F1-Score:  {metrics['f1_score']:.2%}")
        except Exception as e:
            print(f"     [跳过] 无法读取评估指标: {e}")

    print(f"\n{'=' * 60}")
    print("  训练信息展示完毕")
    print("=" * 60)


# ═══════════════════════════════════════════════════════════
#  训练图表（调用模块二 report_api）
# ═══════════════════════════════════════════════════════════

def generate_charts(module2_dir: str, output_dir: str):
    """调用模块二的 report_api 生成训练曲线/混淆矩阵/对比图。"""
    if module2_dir not in sys.path:
        sys.path.insert(0, module2_dir)
    from report_api import generate_all_charts

    os.makedirs(output_dir, exist_ok=True)
    print("\n[图表] 正在生成训练相关图表（调用模块二 report_api）...")
    files = generate_all_charts()
    print(f"\n[图表] 全部生成完毕，共 {len(files)} 组")
    return files


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    from breed_recognition import recognize_image

    if len(sys.argv) < 2:
        print("用法: python effect_analysis.py <图片路径> [--model resnet50]")
        sys.exit(1)

    image = sys.argv[1]
    model = "resnet50"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        model = sys.argv[idx + 1]

    predict_fn = lambda path: recognize_image(path, model=model)
    results, chart = analyze(image, predict_fn, model_name=model)

    print(f"\n{'='*60}")
    print(f"  分析摘要")
    print(f"{'='*60}")
    normal = results["正常"]
    print(f"  正常场景: {normal['breed']} ({normal['confidence']:.2%})")
    for name in ["遮挡", "低光照", "复杂背景"]:
        r = results[name]
        diff = normal["confidence"] - r["confidence"]
        arrow = "↓" if diff > 0 else "↑"
        print(f"  {name}: {r['breed']} ({r['confidence']:.2%}) "
              f"{arrow}{abs(diff):.1%}")
