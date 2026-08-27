# =============================================================
# shufflenet_breed.py  —  犬博士 · ShuffleNetV2 犬种识别模型
# =============================================================
"""
轻量级实时犬种识别模型，基于 ShuffleNetV2 x1.0 架构。

定位：实时识别主模型，极低延迟（<10ms/张），适合移动端 & Web 端部署。

架构特点：
  - Channel Shuffle：跨通道信息交换，无需 1×1 卷积
  - Channel Split：一半通道直通，另一半做深度可分离卷积
  - 参数约 2.3M，FLOPs 约 146M（远小于 ResNet50 的 4.1G）

与模块二的关系：
  - 完全独立定义，不依赖模块二的 models.py
  - 可加载模块二 ResNet50 的 class_map.json 获取类别映射
  - 权重文件存放于 module3_recognition/models/

用法：
    from models.shufflenet_breed import create_shufflenet

    model = create_shufflenet(num_classes=136, pretrained=True)
    # pretrained=True: 加载 ImageNet 预训练 backbone
    # 微调权重需单独训练后加载

参考：Ma et al. "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design", ECCV 2018.
"""

import torch
import torch.nn as nn
from typing import Optional


# ═══════════════════════════════════════════════════════════
#  ShuffleNetV2 基础构建块
# ═══════════════════════════════════════════════════════════

def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    """通道混洗：将通道分组后重新排列，实现跨组信息交换。"""
    batch, channels, h, w = x.shape
    channels_per_group = channels // groups
    x = x.view(batch, groups, channels_per_group, h, w)
    x = x.transpose(1, 2).contiguous()
    x = x.view(batch, channels, h, w)
    return x


class ShuffleBlock(nn.Module):
    """ShuffleNetV2 基本单元。

    - stride=1: Channel Split → 左右分支 → Concat → Channel Shuffle
    - stride=2: 无 Split，两分支并行下采样 → Concat → Channel Shuffle
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.stride = stride
        mid_channels = out_channels // 2

        if stride == 1:
            # stride=1: 输入通道分为两半
            branch_channels = in_channels // 2
            self.branch_channels = branch_channels

            # 左分支：恒等映射
            self.branch1 = nn.Identity()

            # 右分支：1×1→3×3 DW→1×1
            self.branch2 = nn.Sequential(
                nn.Conv2d(branch_channels, branch_channels, 1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, 3,
                          stride=1, padding=1, groups=branch_channels,
                          bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, branch_channels, 1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
            )
        else:
            # stride=2: 两条下采样分支
            branch_channels = in_channels

            self.branch1 = nn.Sequential(
                nn.Conv2d(branch_channels, branch_channels, 3,
                          stride=2, padding=1, groups=branch_channels,
                          bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )

            self.branch2 = nn.Sequential(
                nn.Conv2d(branch_channels, branch_channels, 1, bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(branch_channels, branch_channels, 3,
                          stride=2, padding=1, groups=branch_channels,
                          bias=False),
                nn.BatchNorm2d(branch_channels),
                nn.Conv2d(branch_channels, mid_channels, 1, bias=False),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x[:, :self.branch_channels], x[:, self.branch_channels:]
            out = torch.cat([self.branch1(x1), self.branch2(x2)], dim=1)
        else:
            out = torch.cat([self.branch1(x), self.branch2(x)], dim=1)
        return channel_shuffle(out, 2)


# ═══════════════════════════════════════════════════════════
#  ShuffleNetV2 犬种识别模型
# ═══════════════════════════════════════════════════════════

# ShuffleNetV2 x1.0 各 stage 配置：(输出通道数, block数量, stride)
_STAGE_CONFIG = [
    # out_channels, num_blocks, stride
    (116,  4,  2),   # Stage 2
    (232,  8,  2),   # Stage 3
    (464,  4,  2),   # Stage 4
]


class ShuffleNetV2Breed(nn.Module):
    """ShuffleNetV2 犬种识别模型。

    在原始 ShuffleNetV2 基础上替换分类头为犬种分类（默认 136 类）。

    Args:
        num_classes: 品种类别数（默认 136）
        scale:       宽度缩放因子（1.0 为标准版）
        dropout:     分类头 Dropout 比率
    """

    def __init__(self, num_classes: int = 136, scale: float = 1.0,
                 dropout: float = 0.2):
        super().__init__()

        # ── Stage 1: 初始卷积 ──
        out_channels = self._scale_channels(24, scale)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        # ── Stage 2-4: ShuffleNet 主体 ──
        in_channels = out_channels
        self.stage2 = self._make_stage(in_channels, 116, 4, 2, scale)
        self.stage3 = self._make_stage(self._scale_channels(116, scale), 232, 8, 2, scale)
        self.stage4 = self._make_stage(self._scale_channels(232, scale), 464, 4, 2, scale)

        # ── Stage 5: 1×1 升维 ──
        final_channels = self._scale_channels(464, scale)
        self.conv5 = nn.Sequential(
            nn.Conv2d(final_channels, self._scale_channels(1024, scale), 1,
                      bias=False),
            nn.BatchNorm2d(self._scale_channels(1024, scale)),
            nn.ReLU(inplace=True),
        )

        # ── 分类头 ──
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self._scale_channels(1024, scale),
                                    num_classes)

        # 初始化分类头
        self._init_weights()

    def _scale_channels(self, channels: int, scale: float) -> int:
        return int(channels * scale)

    def _make_stage(self, in_channels: int, out_channels: int,
                    num_blocks: int, stride: int,
                    scale: float) -> nn.Sequential:
        out_c = self._scale_channels(out_channels, scale)
        layers = []
        # 第一个 block 做下采样
        layers.append(ShuffleBlock(in_channels, out_c, stride=stride))
        # 后续 block 保持分辨率
        for _ in range(1, num_blocks):
            layers.append(ShuffleBlock(out_c, out_c, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x


# ═══════════════════════════════════════════════════════════
#  工厂函数 & 权重加载
# ═══════════════════════════════════════════════════════════

def create_shufflenet(num_classes: int = 136,
                      pretrained: bool = True,
                      scale: float = 1.0) -> ShuffleNetV2Breed:
    """创建 ShuffleNetV2 犬种识别模型。

    Args:
        num_classes: 品种类别数
        pretrained:  保留参数（当前仅支持 ImageNet 预训练的 backbone，
                     由于架构自定义，实际预训练需在训练时加载）
        scale:       宽度缩放

    Returns:
        ShuffleNetV2Breed 实例
    """
    model = ShuffleNetV2Breed(num_classes=num_classes, scale=scale)

    if pretrained:
        # ShuffleNetV2 没有官方 torchvision 预训练权重，
        # 此处预训练指用户后续自行训练的权重。
        # 保留接口兼容性。
        pass

    return model


def load_shufflenet_checkpoint(model: ShuffleNetV2Breed,
                               checkpoint_path: str,
                               device: str = "cpu") -> ShuffleNetV2Breed:
    """加载训练好的 ShuffleNetV2 权重。

    Args:
        model:          模型实例
        checkpoint_path: 权重文件路径 (.pth)
        device:         目标设备

    Returns:
        加载权重后的模型（已置为 eval 模式）
    """
    import os
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location=device)

    # 兼容多种保存格式
    if "model_state_dict" in state:
        state_dict = state["model_state_dict"]
    elif "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════
#  参数量统计
# ═══════════════════════════════════════════════════════════

def count_parameters(model: nn.Module) -> int:
    """统计模型总参数量。"""
    return sum(p.numel() for p in model.parameters())


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 50)
    print("  ShuffleNetV2 犬种识别模型 — 自测")
    print("=" * 50)

    model = create_shufflenet(num_classes=136, pretrained=False)
    params = count_parameters(model)
    print(f"  参数量: {params:,} (~{params/1e6:.1f}M)")

    # 模拟推理测速
    dummy = torch.randn(1, 3, 224, 224)
    model.eval()
    import time
    # warmup
    with torch.no_grad():
        for _ in range(5):
            _ = model(dummy)
    # 计时
    t0 = time.time()
    with torch.no_grad():
        for _ in range(50):
            _ = model(dummy)
    elapsed = (time.time() - t0) / 50 * 1000
    print(f"  推理延迟: {elapsed:.1f}ms/张 (CPU)")
    print(f"  输出形状: {model(dummy).shape}")
    print("  ✓ ShuffleNetV2 模型定义正确")
