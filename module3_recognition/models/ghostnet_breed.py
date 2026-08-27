# =============================================================
# ghostnet_breed.py  —  犬博士 · GhostNet 犬种识别模型
# =============================================================
"""
轻量级实时犬种识别模型，基于 GhostNet 1.0x 架构。

定位：实时识别备选模型，在保持低延迟的同时提供比 ShuffleNetV2 略高的精度。

架构特点：
  - Ghost Module：用廉价线性变换（3×3 DW Conv）生成"幽灵特征图"，
    大幅减少 1×1 卷积的计算量（约 50%）
  - SE 注意力：在 Ghost Bottleneck 中嵌入 Squeeze-and-Excitation 模块
  - 参数约 5.2M，FLOPs 约 142M

与模块二的关系：
  - 完全独立定义，不依赖模块二的 models.py
  - 与模块二的 MobileNetV3 架构不同（Ghost Module ≠ 深度可分离卷积 +
    线性瓶颈倒残差）
  - 权重文件存放于 module3_recognition/models/

用法：
    from models.ghostnet_breed import create_ghostnet

    model = create_ghostnet(num_classes=136, pretrained=True)

参考：Han et al. "GhostNet: More Features from Cheap Operations", CVPR 2020.
"""

import torch
import torch.nn as nn
from typing import Optional, List
import math


# ═══════════════════════════════════════════════════════════
#  GhostNet 基础构建块
# ═══════════════════════════════════════════════════════════

class SEModule(nn.Module):
    """Squeeze-and-Excitation 注意力模块。

    对通道维度做全局平均池化 → 两个 FC 层学习通道权重 → Sigmoid 重标定。
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class GhostModule(nn.Module):
    """Ghost 模块：用廉价操作生成额外的特征图。

    分两步：
      1. 普通 1×1 卷积生成一半特征图（intrinsic）
      2. 对 intrinsic 做 3×3 深度可分离卷积生成另一半（ghost）
      3. 拼接 → 输出
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 1, ratio: int = 2,
                 dw_size: int = 3, stride: int = 1,
                 use_relu: bool = True):
        super().__init__()
        self.out_channels = out_channels
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        # 主卷积分支
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size,
                      stride=stride, padding=kernel_size // 2,
                      bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if use_relu else nn.Identity(),
        )

        # 廉价操作分支
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size,
                      stride=1, padding=dw_size // 2,
                      groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if use_relu else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return torch.cat([x1, x2], dim=1)


class GhostBottleneck(nn.Module):
    """GhostNet 瓶颈模块。

    - stride=1: GhostModule 扩展 → GhostModule 压缩 + SE + 残差连接
    - stride=2: 下采样路径 + GhostModule 扩展 → GhostModule 压缩 + SE
    """

    def __init__(self, in_channels: int, mid_channels: int,
                 out_channels: int, kernel_size: int = 3,
                 stride: int = 1, use_se: bool = False):
        super().__init__()
        self.stride = stride
        self.use_shortcut = (stride == 1 and in_channels == out_channels)

        # 第一层 GhostModule（扩展）
        self.ghost1 = GhostModule(in_channels, mid_channels,
                                  kernel_size=1, dw_size=3, stride=1,
                                  use_relu=True)

        # 深度卷积（下采样时用）
        if stride == 2:
            self.dw_conv = nn.Sequential(
                nn.Conv2d(mid_channels, mid_channels, kernel_size,
                          stride=stride, padding=kernel_size // 2,
                          groups=mid_channels, bias=False),
                nn.BatchNorm2d(mid_channels),
            )
        else:
            self.dw_conv = nn.Identity()

        # SE 模块
        self.se = SEModule(mid_channels) if use_se else nn.Identity()

        # 第二层 GhostModule（压缩）
        self.ghost2 = GhostModule(mid_channels, out_channels,
                                  kernel_size=1, dw_size=3, stride=1,
                                  use_relu=False)

        # 残差路径的下采样
        if stride == 2:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size,
                          stride=stride, padding=kernel_size // 2,
                          groups=in_channels, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.ghost1(x)
        if self.stride == 2:
            residual = self.shortcut(residual)
            out = self.dw_conv(out)
        out = self.se(out)
        out = self.ghost2(out)

        if self.use_shortcut:
            out = out + residual
        else:
            out = out + residual if self.stride == 2 else out
        return out


# ═══════════════════════════════════════════════════════════
#  GhostNet 犬种识别模型
# ═══════════════════════════════════════════════════════════

# GhostNet 1.0x 各 stage 配置
# (输入通道, 中间通道, 输出通道, kernel_size, stride, use_se)
_GHOSTNET_CONFIG = [
    # in,  mid, out, k,  s, se
    (16,   16,  16,  3,  1,  False),   # bottleneck 1
    (16,   48,  24,  3,  2,  False),   # bottleneck 2
    (24,   72,  24,  3,  1,  False),   # bottleneck 3
    (24,   72,  40,  5,  2,  True),    # bottleneck 4
    (40,   120, 40,  5,  1,  True),    # bottleneck 5
    (40,   240, 80,  3,  2,  False),   # bottleneck 6
    (80,   200, 80,  3,  1,  False),   # bottleneck 7
    (80,   184, 80,  3,  1,  False),   # bottleneck 8
    (80,   184, 80,  3,  1,  False),   # bottleneck 9
    (80,   480, 112, 3,  1,  True),    # bottleneck 10
    (112,  672, 112, 3,  1,  True),    # bottleneck 11
    (112,  672, 160, 5,  2,  True),    # bottleneck 12
    (160,  960, 160, 5,  1,  False),   # bottleneck 13
    (160,  960, 160, 5,  1,  True),    # bottleneck 14
    (160,  960, 160, 5,  1,  False),   # bottleneck 15
    (160,  960, 160, 5,  1,  True),    # bottleneck 16
]


class GhostNetBreed(nn.Module):
    """GhostNet 犬种识别模型。

    在原始 GhostNet 基础上替换分类头为犬种分类（默认 136 类）。

    Args:
        num_classes: 品种类别数（默认 136）
        width_mult:  宽度缩放因子（1.0 为标准版）
        dropout:     分类头 Dropout 比率
    """

    def __init__(self, num_classes: int = 136, width_mult: float = 1.0,
                 dropout: float = 0.2):
        super().__init__()

        # ── 初始卷积层 ──
        out_channels = self._make_divisible(16 * width_mult, 4)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(3, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # ── Ghost Bottleneck Stages ──
        in_channels = out_channels
        self.bottlenecks = nn.ModuleList([])
        for cfg in _GHOSTNET_CONFIG:
            in_c = self._make_divisible(cfg[0] * width_mult, 4)
            mid_c = self._make_divisible(cfg[1] * width_mult, 4)
            out_c = self._make_divisible(cfg[2] * width_mult, 4)
            self.bottlenecks.append(
                GhostBottleneck(in_c, mid_c, out_c,
                                kernel_size=cfg[3],
                                stride=cfg[4],
                                use_se=cfg[5])
            )
            in_channels = out_c

        # ── 最终卷积 ──
        final_channels = self._make_divisible(960 * width_mult, 4)
        self.conv_head = nn.Sequential(
            nn.Conv2d(in_channels, final_channels, 1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.ReLU(inplace=True),
        )

        # ── 分类头 ──
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(final_channels, num_classes)

        self._init_weights()

    @staticmethod
    def _make_divisible(v: float, divisor: int = 4) -> int:
        """确保通道数能被 divisor 整除。"""
        new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v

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
        x = self.conv_stem(x)
        for bottleneck in self.bottlenecks:
            x = bottleneck(x)
        x = self.conv_head(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x


# ═══════════════════════════════════════════════════════════
#  工厂函数 & 权重加载
# ═══════════════════════════════════════════════════════════

def create_ghostnet(num_classes: int = 136,
                    pretrained: bool = True,
                    width_mult: float = 1.0) -> GhostNetBreed:
    """创建 GhostNet 犬种识别模型。

    Args:
        num_classes: 品种类别数
        pretrained:  保留参数（当前仅支持 ImageNet 预训练的 backbone，
                     实际预训练需在训练时加载）
        width_mult:  宽度缩放

    Returns:
        GhostNetBreed 实例
    """
    model = GhostNetBreed(num_classes=num_classes, width_mult=width_mult)

    if pretrained:
        # GhostNet 没有官方 torchvision 预训练权重，
        # 此处预训练指用户后续自行训练的权重。
        # 保留接口兼容性。
        pass

    return model


def load_ghostnet_checkpoint(model: GhostNetBreed,
                             checkpoint_path: str,
                             device: str = "cpu") -> GhostNetBreed:
    """加载训练好的 GhostNet 权重。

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
    print("  GhostNet 犬种识别模型 — 自测")
    print("=" * 50)

    model = create_ghostnet(num_classes=136, pretrained=False)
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
    print("  ✓ GhostNet 模型定义正确")
