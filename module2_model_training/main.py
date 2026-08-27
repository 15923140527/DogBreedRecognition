# =============================================================
# main.py  —  模块2：一键启动训练 + 评估 + 可视化
# =============================================================
"""
使用方法：
  cd D:\桌面\大三综合设计\module2_model_training
  conda activate pytorch
  python main.py [--models resnet50 mobilenet] [--epochs 30] [--batch 32] [--lr 1e-3]

★ 新数据集已更新为 178 品种，4万张图片。
  数据集路径：D:\桌面\大三综合设计\数据集.zip\数据集\数据集\split_dataset

示例（快速测试，5 个 epoch）：
  python main.py --epochs 5

示例（只训练 mobilenet，30 epoch 完整训练）：
  python main.py --models mobilenet --epochs 30

示例（完整训练两个模型）：
  python main.py --models resnet50 mobilenet --epochs 30

注意：首次运行会扫描训练集标签并生成 class_map.json（约需 1 分钟），
      之后再次运行会直接读缓存，无需重复扫描。
"""
import os
import sys
import json
import argparse

import config
from train import train_model
from evaluate import run_full_evaluation


# ─────────────────────────────────────────
#  命令行参数
# ─────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="犬博士 — 模块2：宠物品种识别模型训练"
    )
    parser.add_argument(
        "--models", nargs="+", default=config.MODELS_TO_TRAIN,
        choices=["resnet50", "mobilenet"],
        help="要训练的模型列表（默认: resnet50 mobilenet）",
    )
    parser.add_argument(
        "--epochs", type=int, default=config.NUM_EPOCHS,
        help=f"训练轮数（默认: {config.NUM_EPOCHS}）",
    )
    parser.add_argument(
        "--batch", type=int, default=config.BATCH_SIZE,
        help=f"批大小（默认: {config.BATCH_SIZE}）",
    )
    parser.add_argument(
        "--lr", type=float, default=config.LR,
        help=f"初始学习率（默认: {config.LR}）",
    )
    parser.add_argument(
        "--eval_only", action="store_true",
        help="跳过训练，只对已保存的最优模型做评估和可视化",
    )
    return parser.parse_args()


# ─────────────────────────────────────────
#  打印参数汇总
# ─────────────────────────────────────────
def print_banner(args):
    print("\n" + "=" * 65)
    print("   犬博士宠物品种鉴别系统  ·  模块2：模型训练与评估")
    print("=" * 65)
    print(f"  模型     : {args.models}")
    print(f"  Epoch    : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  LR       : {args.lr}")
    print(f"  数据集   : {config.DATASET_ROOT}")
    print(f"  输出目录 : {config.OUTPUT_DIR}")
    print("=" * 65 + "\n")


# ─────────────────────────────────────────
#  主流程
# ─────────────────────────────────────────
def main():
    args = parse_args()
    print_banner(args)

    # 确保目录存在
    for d in [config.CHECKPOINT_DIR, config.OUTPUT_DIR,
              config.FIGURE_DIR, config.LOG_DIR]:
        os.makedirs(d, exist_ok=True)

    histories = []

    # ────── 训练阶段 ──────
    if not args.eval_only:
        for model_name in args.models:
            print(f"\n{'▶'*3}  开始训练: {model_name.upper()}  {'◀'*3}")
            history = train_model(
                model_name  = model_name,
                num_epochs  = args.epochs,
                batch_size  = args.batch,
                lr          = args.lr,
            )
            histories.append(history)
    else:
        # eval_only 模式：从日志目录加载历史
        print("eval_only 模式：跳过训练，读取已有训练历史...")
        for model_name in args.models:
            p = os.path.join(config.LOG_DIR, f"history_{model_name}.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as f:
                    histories.append(json.load(f))
                print(f"  已加载历史: {p}")
            else:
                print(f"  [警告] 找不到 {p}，跳过该模型评估。")

    # ────── 评估阶段 ──────
    if histories:
        print(f"\n{'▶'*3}  开始评估 & 可视化  {'◀'*3}")
        all_metrics = run_full_evaluation(histories)

        # 打印最终汇总
        print("\n" + "=" * 65)
        print("  最终性能汇总（测试集）")
        print("=" * 65)
        header = f"  {'模型':<12} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
        print(header)
        print("  " + "-" * 45)
        for m in all_metrics:
            print(f"  {m['model_name'].upper():<12} "
                  f"{m['accuracy']*100:>9.2f}% "
                  f"{m['precision']*100:>9.2f}% "
                  f"{m['recall']*100:>9.2f}% "
                  f"{m['f1_score']*100:>9.2f}%")
        print("=" * 65)

        print(f"\n所有图表已保存至: {config.FIGURE_DIR}")
        print("模型权重已保存至:", config.CHECKPOINT_DIR)
        print("\n✔  模块2 全部任务完成！")
    else:
        print("\n[警告] 没有可评估的历史记录，请先完成训练。")


if __name__ == "__main__":
    main()
