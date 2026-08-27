# =============================================================
# run_analysis.py  —  犬博士 · 模块三 主入口
# =============================================================
"""
主入口脚本，串联 5 个功能模块：
  image_input.py       — 图像读取 + 场景模拟
  breed_recognition.py — 品种识别（调用模块二 API）
  info_recommend.py    — 品种知识库推荐
  smart_assist.py      — 智能辅助分析（健康/体型/护理）
  effect_analysis.py   — 多场景效果分析 + 图表生成

用法：
  # 基本：分析一张图片
  python run_analysis.py <图片路径>

  # 指定模型
  python run_analysis.py <图片路径> --model resnet50

  # 显示训练信息（不需要图片）
  python run_analysis.py --info

  # 生成训练图表（不需要图片）
  python run_analysis.py --charts

  # 全量分析
  python run_analysis.py <图片> --info --charts --output ./out
"""

import os
import sys
import json
import argparse

# ── 导入自己的模块 ──
from breed_recognition import BreedRecognizer, find_module2_dir
from effect_analysis import analyze, show_training_info, generate_charts
from info_recommend import get_breed_info, format_breed_card
from smart_assist_extend import SmartAssistExtend, format_extend_result
from disease_alert import get_disease_alert, format_disease_card


def main():
    parser = argparse.ArgumentParser(
        description="犬博士 · 模块三 识别效果分析（纯后端）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run_analysis.py dog.jpg                          # 分析一张图片
  python run_analysis.py dog.jpg --model shufflenet        # 模块三自有实时模型
  python run_analysis.py dog.jpg --model resnet50          # 指定模型
  python run_analysis.py dog.jpg --output ./results        # 指定输出目录
  python run_analysis.py --info                            # 显示训练信息
  python run_analysis.py --charts                          # 生成训练图表
  python run_analysis.py dog.jpg --info --charts --output ./out  # 全量分析
        """
    )

    parser.add_argument("image", nargs="?", default=None,
                        help="待分析的狗狗图片路径")
    parser.add_argument("--model", default="resnet50",
                        choices=["shufflenet", "ghostnet",
                                 "mobilenet", "resnet50"],
                        help="模型选择: shufflenet/ghostnet(模块三自有,实时) "
                             "resnet50/mobilenet(模块二,离线) [默认 resnet50]")
    parser.add_argument("--output", default="./analysis_results",
                        help="输出目录（默认 ./analysis_results）")
    parser.add_argument("--module2_dir", default=None,
                        help="模块二代码目录（默认自动检测）")
    parser.add_argument("--info", action="store_true",
                        help="显示训练信息（不需要图片）")
    parser.add_argument("--charts", action="store_true",
                        help="生成训练图表（不需要图片）")

    args = parser.parse_args()

    # 检查是否至少指定了一个操作
    if args.image is None and not args.info and not args.charts:
        parser.print_help()
        print("\n[错误] 请至少指定一张图片、--info 或 --charts")
        sys.exit(1)

    # 查找模块二
    module2_dir = args.module2_dir or find_module2_dir()
    if module2_dir is None:
        print("[错误] 找不到模块二代码目录，请用 --module2_dir 指定")
        sys.exit(1)
    print(f"[信息] 模块二目录: {module2_dir}")

    output_dir = os.path.abspath(args.output)
    os.makedirs(output_dir, exist_ok=True)

    # ── 训练信息（纯文本）──
    if args.info:
        show_training_info(module2_dir)

    # ── 训练图表 ──
    if args.charts:
        generate_charts(module2_dir, output_dir)

    # ── 场景分析（需要图片）──
    if args.image:
        # 初始化识别器
        recognizer = BreedRecognizer(module2_dir=module2_dir,
                                     model_name=args.model)
        recognizer.load()

        # 包装识别函数：recognize() 返回 (breed, conf, top3)
        # 但 effect_analysis.py 的 predict_fn 期望 (breed, conf)
        def predict_fn(path):
            result = recognizer.recognize(path)
            if len(result) == 3:
                return result[0], result[1]
            return result[0], result[1]

        # 执行多场景分析
        results, chart_path = analyze(
            args.image, predict_fn,
            model_name=args.model,
            output_dir=output_dir,
        )

        if results:
            # 保存 JSON
            json_path = os.path.join(output_dir, "scenario_results.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"[JSON] 详细结果已保存 → {json_path}")

            # ── 品种信息推荐 ──
            normal_breed = results["正常"]["breed"]
            breed_info = get_breed_info(normal_breed)
            if breed_info:
                print(f"\n{'='*60}")
                print(f"  品种信息推荐")
                print(f"{'='*60}")
                print(format_breed_card(breed_info))
            else:
                print(f"\n[信息] 知识库中暂无「{normal_breed}」的详细资料")

            # ── 疾病提示 ──
            disease_alert = get_disease_alert(normal_breed)
            print(f"\n{'='*60}")
            print(f"  疾病健康提示")
            print(f"{'='*60}")
            print(format_disease_card(disease_alert))

            # ── 智能辅助扩展 ──
            ext = SmartAssistExtend()
            extend_result = ext.analyze(normal_breed, age_months=12)
            print(f"\n{'='*60}")
            print(f"  智能辅助扩展")
            print(f"{'='*60}")
            print(format_extend_result(extend_result))

            # ── 文本摘要 ──
            normal = results["正常"]
            print(f"\n{'='*60}")
            print(f"  分析摘要")
            print(f"{'='*60}")
            print(f"  正常场景识别: {normal['breed']} "
                  f"({normal['confidence']:.2%})")
            for name in ["遮挡", "低光照", "复杂背景"]:
                r = results[name]
                diff = normal["confidence"] - r["confidence"]
                arrow = "↓" if diff > 0 else "↑"
                print(f"  {name}: {r['breed']} ({r['confidence']:.2%}) "
                      f"{arrow}{abs(diff):.1%}")

    # ── 汇总 ──
    print(f"\n[完成] 所有结果保存在: {output_dir}")
    if args.image:
        print(f"  - scenario_analysis.png  场景对比图表")
        print(f"  - scenario_results.json  详细数据")
    if args.charts:
        print(f"  - training_curve_*.png   训练曲线")
        print(f"  - confusion_*.png        混淆矩阵")
        print(f"  - model_comparison.png   模型对比")


if __name__ == "__main__":
    main()
