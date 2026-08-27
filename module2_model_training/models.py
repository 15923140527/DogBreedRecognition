# =============================================================
# models.py  —  模块2：模型定义
#   - ResNet50（带 CBAM 通道 + 空间注意力机制）
#   - MobileNetV3-Large
#   两种模型均支持迁移学习（ImageNet 预训练权重）
#   （已更新：num_classes 改为动态传入，适配 100+ 品种分类）
# =============================================================
import torch
import torch.nn as nn
import torchvision.models as tv_models
import config


# ─────────────────────────────────────────
#  CBAM 注意力模块（Channel + Spatial Attention）
# ─────────────────────────────────────────
class ChannelAttention(nn.Module):
    """通道注意力：用全局平均池化 + 全局最大池化学习通道权重。"""
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        mid = max(in_channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.shared_mlp(self.avg_pool(x))
        mx  = self.shared_mlp(self.max_pool(x))
        out = self.sigmoid(avg + mx)
        return out.unsqueeze(-1).unsqueeze(-1) * x


class SpatialAttention(nn.Module):
    """空间注意力：在通道维度做平均/最大后用卷积学习空间权重。"""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=pad, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return attn * x


class CBAM(nn.Module):
    """CBAM = 先通道注意力，再空间注意力。"""
    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(in_channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


# ─────────────────────────────────────────
#  ResNet50 + CBAM
# ─────────────────────────────────────────
class ResNet50WithCBAM(nn.Module):
    """
    ResNet50 迁移学习 + CBAM 注意力模块（插在 layer4 之后）。
    num_classes 动态传入，支持任意类别数（4 类或 100+ 类均可）。
    """
    def __init__(self, num_classes: int,
                 pretrained: bool = True,
                 freeze_backbone: bool = config.FREEZE_BACKBONE):
        super().__init__()

        # 加载预训练 ResNet50
        backbone = tv_models.resnet50(
            weights=tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        )

        # 拆分成特征提取部分 + 分类头
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1,
                                    backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # 在 layer4 输出（2048 通道）后加 CBAM
        self.cbam = CBAM(2048)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # 类别数越多，dropout 适当增大防过拟合
        dropout_p = 0.5 if num_classes > 50 else 0.4
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(2048, num_classes)

        # 可选：冻结骨干网络
        if freeze_backbone:
            for p in [*self.layer0.parameters(),
                      *self.layer1.parameters(),
                      *self.layer2.parameters(),
                      *self.layer3.parameters()]:
                p.requires_grad = False

        self._init_classifier()

    def _init_classifier(self):
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x):
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.cbam(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


# ─────────────────────────────────────────
#  MobileNetV3-Large
# ─────────────────────────────────────────
class MobileNetV3(nn.Module):
    """
    MobileNetV3-Large 迁移学习，替换分类头适配目标类别数。
    轻量级模型，适合边缘部署与快速推理。
    num_classes 动态传入。
    """
    def __init__(self, num_classes: int,
                 pretrained: bool = True,
                 freeze_backbone: bool = config.FREEZE_BACKBONE):
        super().__init__()

        backbone = tv_models.mobilenet_v3_large(
            weights=tv_models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        )

        # 保留特征提取部分
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        # 替换分类头（类别越多，中间层适当加宽）
        in_features = backbone.classifier[0].in_features
        hidden      = 1024 if num_classes > 50 else 512
        dropout_p   = 0.5  if num_classes > 50 else 0.4
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Hardswish(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, num_classes),
        )

        if freeze_backbone:
            for p in self.features.parameters():
                p.requires_grad = False

        self._init_classifier()

    def _init_classifier(self):
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ─────────────────────────────────────────
#  工厂函数
# ─────────────────────────────────────────
def build_model(model_name: str,
                num_classes: int = None,
                pretrained: bool = True) -> nn.Module:
    """
    根据名称构建模型。
    model_name : 'resnet50' | 'mobilenet'
    num_classes: 分类头输出维度；若为 None，则自动读取 config.NUM_CLASSES
    """
    # num_classes 默认从 config 读取（运行时已被 dataset.build_class_map() 更新）
    if num_classes is None:
        num_classes = config.NUM_CLASSES
    assert num_classes > 0, "num_classes 必须 > 0，请先调用 dataset.get_dataloaders() 初始化类别映射"

    name = model_name.lower().strip()
    if name == "resnet50":
        return ResNet50WithCBAM(num_classes=num_classes, pretrained=pretrained)
    elif name in ("mobilenet", "mobilenetv3", "mobilenet_v3"):
        return MobileNetV3(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"未知模型名称: {model_name}，可选: resnet50 | mobilenet")


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── 调试 ───
if __name__ == "__main__":
    import torch
    # 测试动态类别数（模拟178类）
    TEST_NUM_CLASSES = 178
    x = torch.randn(2, 3, 224, 224)
    for name in ["resnet50", "mobilenet"]:
        m = build_model(name, num_classes=TEST_NUM_CLASSES)
        out = m(x)
        params = count_parameters(m)
        print(f"{name:12s}  输出形状: {out.shape}  可训练参数: {params/1e6:.2f}M")
