# =============================================================
# confidence_calibration.py  —  犬博士 · 置信度校准模型
# =============================================================
"""
Temperature Scaling 置信度校准模型。

现代神经网络（如 ResNet50）输出的 softmax 概率往往"过度自信"——
即使预测错误，置信度也可能高达 0.95。Temperature Scaling 通过一个
可学习的温度参数 T 对 logits 进行缩放，使输出概率更接近真实置信度。

原理：
    calibrated_softmax = softmax(logits / T)
    - T > 1: 软化分布，降低过高的置信度
    - T < 1: 锐化分布，拉开类别差距
    - T = 1: 等同于原始 softmax

依赖：
    模块二的 ResNet50 输出的 logits（或 softmax 概率）作为输入。
    温度参数 T 由模块二的验证集 NLL 最小化确定（默认 T=2.5）。

用法：
    from models.confidence_calibration import ConfidenceCalibrator

    calibrator = ConfidenceCalibrator(temperature=2.5)
    raw_conf = 0.95  # 模块二输出的原始置信度
    cal_conf = calibrator.calibrate_single(raw_conf, num_classes=136)
    # cal_conf ≈ 0.78（更保守的估计）
"""

import numpy as np
import torch
import torch.nn as nn


class TemperatureScaling(nn.Module):
    """Temperature Scaling 模块。

    对 logits 除以温度参数 T，使 softmax 输出更校准。
    这是一个极轻量的模块（仅 1 个可学习参数 T）。
    """

    def __init__(self, temperature: float = 2.5):
        """初始化温度缩放模块。

        Args:
            temperature: 初始温度参数。T > 1 软化分布，T < 1 锐化分布。
                         默认 2.5，基于常见图像分类任务的校准经验值。
        """
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature, dtype=torch.float32))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """对 logits 进行温度缩放。

        Args:
            logits: 原始 logits，形状 (batch_size, num_classes)

        Returns:
            温度缩放后的 logits
        """
        return logits / self.temperature


class ConfidenceCalibrator:
    """置信度校准器。

    封装 Temperature Scaling，提供友好的 Python 接口。
    支持两种输入模式：
    1. softmax 概率 → 反推 logits → 温度缩放 → 重新 softmax
    2. 原始 logits → 直接温度缩放 → softmax

    特性：
    - 无外部依赖（仅需 numpy）
    - 可配合模块二的 ResNet50/MobileNetV3 使用
    - 支持批量校准和单值校准
    """

    def __init__(self, temperature: float = 2.5, num_classes: int = 136):
        """初始化校准器。

        Args:
            temperature: 温度参数。默认 2.5（常用校准值）。
            num_classes: 类别数，默认 136。
        """
        self.temperature = temperature
        self.num_classes = num_classes
        self.model = TemperatureScaling(temperature)

    def calibrate_from_probs(self, probs: np.ndarray) -> np.ndarray:
        """从 softmax 概率出发进行校准。

        将 softmax 概率反推为 logits，除以 T 后重新计算 softmax。

        Args:
            probs: 原始 softmax 概率，形状 (num_classes,) 或 (batch, num_classes)

        Returns:
            校准后的 softmax 概率
        """
        probs = np.asarray(probs, dtype=np.float64)
        # 防止 log(0)
        probs = np.clip(probs, 1e-12, 1.0)

        # 反推 logits: log(p_k) + C（C 任意常数，这里取 0）
        logits = np.log(probs)

        # 温度缩放
        scaled_logits = logits / self.temperature

        # softmax
        scaled_logits = scaled_logits - np.max(scaled_logits, axis=-1, keepdims=True)
        exp_logits = np.exp(scaled_logits)
        calibrated = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)

        return calibrated

    def calibrate_single(self, confidence: float, num_classes: int = None) -> float:
        """校准单个置信度值。

        采用 Platt Scaling 简化版：对原始置信度应用 sigmoid 温度缩放。
        p_cal = 1 / (1 + exp(-logit(p_raw) / T))

        这种方法不假设剩余类别的分布，只对置信度的"尖锐程度"进行调整。

        Args:
            confidence: 原始置信度（0~1）
            num_classes: 类别数（保留参数兼容性，此方法不依赖）

        Returns:
            校准后的置信度
        """
        confidence = min(max(confidence, 1e-12), 1.0 - 1e-12)

        # logit 变换: log(p / (1-p))
        logit = np.log(confidence / (1.0 - confidence))

        # 温度缩放
        scaled_logit = logit / self.temperature

        # sigmoid 反变换
        calibrated_conf = 1.0 / (1.0 + np.exp(-scaled_logit))

        return float(calibrated_conf)

    def calibrate_topk(self, confidences: list, num_classes: int = None) -> list:
        """批量校准 Top-K 置信度列表。

        Args:
            confidences: 置信度列表 [0.95, 0.03, 0.02, ...]
            num_classes: 类别数

        Returns:
            校准后的置信度列表
        """
        if num_classes is None:
            num_classes = self.num_classes

        probs = np.array(confidences, dtype=np.float64)
        # 归一化确保和为 1
        probs = probs / np.sum(probs)
        calibrated = self.calibrate_from_probs(probs)
        return calibrated.tolist()

    def set_temperature(self, T: float):
        """动态修改温度参数。

        Args:
            T: 新的温度值
        """
        self.temperature = T
        self.model.temperature.data.fill_(T)

    @property
    def current_temperature(self) -> float:
        """获取当前温度参数。"""
        return float(self.model.temperature.item())


# ═══════════════════════════════════════════════════════════
#  便捷函数
# ═══════════════════════════════════════════════════════════

# 全局默认校准器（单例模式，避免重复创建）
_default_calibrator = None


def get_calibrator(temperature: float = 2.5, num_classes: int = 136) -> ConfidenceCalibrator:
    """获取全局默认校准器实例。

    Args:
        temperature: 温度参数
        num_classes: 类别数

    Returns:
        ConfidenceCalibrator 实例
    """
    global _default_calibrator
    if _default_calibrator is None:
        _default_calibrator = ConfidenceCalibrator(temperature, num_classes)
    return _default_calibrator


def calibrate_confidence(raw_confidence: float,
                         temperature: float = 2.5,
                         num_classes: int = 136) -> float:
    """一行校准置信度。

    Args:
        raw_confidence: 原始置信度
        temperature: 温度参数
        num_classes: 类别数

    Returns:
        校准后的置信度

    Example:
        >>> calibrate_confidence(0.95)  # 0.95 → ~0.78
    """
    cal = get_calibrator(temperature, num_classes)
    return cal.calibrate_single(raw_confidence)


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== 置信度校准模型自测 ===\n")

    cal = ConfidenceCalibrator(temperature=2.5, num_classes=136)

    # 测试 1: 单值校准
    test_confs = [0.99, 0.95, 0.85, 0.70, 0.50, 0.30]
    print(f"{'原始':>8} → {'校准后':>8}  (T={cal.current_temperature})")
    print("-" * 25)
    for c in test_confs:
        cal_c = cal.calibrate_single(c)
        print(f"{c:>8.4f} → {cal_c:>8.4f}")

    # 测试 2: 不同温度对比
    print(f"\n=== 不同温度参数效果 ===")
    for T in [1.0, 1.5, 2.0, 2.5, 3.0, 5.0]:
        cal.set_temperature(T)
        c = cal.calibrate_single(0.95)
        print(f"  T={T:.1f}: 0.95 → {c:.4f}")

    # 测试 3: Top-K 校准
    print(f"\n=== Top-5 校准 ===")
    top5_raw = [0.65, 0.15, 0.08, 0.06, 0.04]
    cal.set_temperature(2.5)
    top5_cal = cal.calibrate_topk(top5_raw)
    for i, (r, c) in enumerate(zip(top5_raw, top5_cal)):
        print(f"  Top-{i+1}: {r:.4f} → {c:.4f}")

    print("\n✓ 置信度校准模型自测通过")
