# =============================================================
# train.py  —  模块2：模型训练核心逻辑
# =============================================================
import os
import time
import json
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

import config
from dataset import get_dataloaders
from models import build_model, count_parameters


# ─────────────────────────────────────────
#  工具函数
# ─────────────────────────────────────────
def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}" +
          (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    return device


# ─────────────────────────────────────────
#  一个 epoch 的训练 / 验证
# ─────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, phase="train"):
    """执行一个 epoch，返回 (loss, accuracy)。"""
    if phase == "train":
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_correct = 0
    total = 0

    with torch.set_grad_enabled(phase == "train"):
        for batch_idx, (inputs, labels) in enumerate(loader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            if phase == "train":
                loss.backward()
                # 梯度裁剪，防止梯度爆炸
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            preds = outputs.argmax(dim=1)
            running_loss    += loss.item() * inputs.size(0)
            running_correct += (preds == labels).sum().item()
            total           += inputs.size(0)

            if phase == "train" and (batch_idx + 1) % config.PRINT_FREQ == 0:
                batch_acc = (preds == labels).float().mean().item()
                print(f"    Batch [{batch_idx+1}/{len(loader)}]  "
                      f"loss={loss.item():.4f}  acc={batch_acc:.4f}")

    epoch_loss = running_loss / total
    epoch_acc  = running_correct / total
    return epoch_loss, epoch_acc


# ─────────────────────────────────────────
#  完整训练流程
# ─────────────────────────────────────────
def train_model(model_name: str,
                num_epochs: int   = config.NUM_EPOCHS,
                batch_size: int   = config.BATCH_SIZE,
                lr: float         = config.LR,
                weight_decay: float = config.WEIGHT_DECAY) -> dict:
    """
    训练指定模型，返回训练历史字典，并保存最优权重。

    返回格式:
    {
        "model_name": str,
        "train_loss": [...],
        "train_acc":  [...],
        "val_loss":   [...],
        "val_acc":    [...],
        "best_val_acc": float,
        "best_epoch": int,
        "param_count": int,
        "train_time_s": float,
    }
    """
    set_seed()
    device = get_device()

    # ------ 数据 ------
    # 临时覆盖 batch_size
    _orig = config.BATCH_SIZE
    config.BATCH_SIZE = batch_size
    dataloaders, class_names, dataset_sizes = get_dataloaders()
    config.BATCH_SIZE = _orig

    # ------ 模型 ------
    model = build_model(model_name).to(device)
    params = count_parameters(model)
    print(f"\n{'='*60}")
    print(f"模型: {model_name.upper()}   可训练参数: {params/1e6:.2f}M")
    print(f"{'='*60}")

    # ------ 损失函数（含标签平滑） ------
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # ------ 优化器（分组学习率：主干 × 0.1，分类头 × 1） ------
    if model_name == "resnet50":
        backbone_params = list(model.layer0.parameters()) + \
                          list(model.layer1.parameters()) + \
                          list(model.layer2.parameters()) + \
                          list(model.layer3.parameters()) + \
                          list(model.layer4.parameters()) + \
                          list(model.cbam.parameters())
        head_params = list(model.classifier.parameters()) + \
                      list(model.avgpool.parameters())
    else:
        backbone_params = list(model.features.parameters())
        head_params     = list(model.classifier.parameters())

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.1},
        {"params": head_params,     "lr": lr},
    ], weight_decay=weight_decay)

    # ------ 学习率调度（余弦退火） ------
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    # ------ 训练循环 ------
    history = {
        "model_name":   model_name,
        "train_loss":   [],
        "train_acc":    [],
        "val_loss":     [],
        "val_acc":      [],
        "best_val_acc": 0.0,
        "best_epoch":   0,
        "param_count":  params,
        "train_time_s": 0.0,
    }

    best_weights  = copy.deepcopy(model.state_dict())
    no_improve    = 0
    t0            = time.time()

    for epoch in range(1, num_epochs + 1):
        current_lr = optimizer.param_groups[-1]["lr"]
        print(f"\nEpoch [{epoch}/{num_epochs}]  lr={current_lr:.2e}")
        print("-" * 45)

        for phase in ("train", "val"):
            loss, acc = run_epoch(
                model, dataloaders[phase], criterion, optimizer, device, phase
            )
            print(f"  {phase:5s} → loss={loss:.4f}  acc={acc:.4f}")

            if phase == "train":
                history["train_loss"].append(round(loss, 6))
                history["train_acc"].append(round(acc, 6))
            else:
                history["val_loss"].append(round(loss, 6))
                history["val_acc"].append(round(acc, 6))

                # 保存最优模型
                if acc > history["best_val_acc"]:
                    history["best_val_acc"] = round(acc, 6)
                    history["best_epoch"]   = epoch
                    best_weights = copy.deepcopy(model.state_dict())
                    ckpt_path = os.path.join(
                        config.CHECKPOINT_DIR, f"best_{model_name}.pth"
                    )
                    torch.save({
                        "epoch":       epoch,
                        "model_name":  model_name,
                        "state_dict":  best_weights,
                        "val_acc":     acc,
                        "class_names": class_names,
                        "num_classes": len(class_names),   # ★ 保存类别数，供 evaluate 加载时恢复
                    }, ckpt_path)
                    print(f"  ★ 新最优 val_acc={acc:.4f} → 已保存 {ckpt_path}")
                    no_improve = 0
                else:
                    no_improve += 1

        scheduler.step()

        # 早停
        if no_improve >= config.EARLY_STOP_PATIENCE:
            print(f"\n早停：连续 {no_improve} 个 epoch 无提升，停止训练。")
            break

    history["train_time_s"] = round(time.time() - t0, 2)
    print(f"\n{'='*60}")
    print(f"训练完成！最优 val_acc={history['best_val_acc']:.4f} "
          f"(epoch {history['best_epoch']})  "
          f"用时 {history['train_time_s']:.0f}s")
    print(f"{'='*60}")

    # 保存训练历史
    hist_path = os.path.join(config.LOG_DIR, f"history_{model_name}.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print(f"训练历史已保存 → {hist_path}")

    return history


# ─── 调试：直接运行只训练 resnet50 ───
if __name__ == "__main__":
    hist = train_model("resnet50", num_epochs=2, batch_size=16)
    print(hist)
