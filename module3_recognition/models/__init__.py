# =============================================================
# models/__init__.py  —  模块三自有模型包
# =============================================================
"""
模块三独立实现的轻量级模型（区别于模块二的 ResNet50+CBAM / MobileNetV3）。

包含：
  ── 识别相关 ──
  - ShuffleNetV2 x1.0   (~1.4M 参数，专为移动端实时推理优化)
  - GhostNet 1.0x       (~2.8M 参数，廉价线性变换减少计算量)

  ── 校准 & 评估 ──
  - ConfidenceCalibrator  (Temperature Scaling 置信度校准)
  - HealthRiskMLP         (7 类健康风险神经网络评分)

用法：
    from models import (create_shufflenet, create_ghostnet,
                        ConfidenceCalibrator, HealthRiskPredictor)

    # 品种识别（轻量模型）
    model = create_shufflenet(num_classes=136, pretrained=True)

    # 置信度校准
    cal = ConfidenceCalibrator(temperature=2.5)
    cal_conf = cal.calibrate_single(0.95)

    # 健康风险预测
    predictor = HealthRiskPredictor(num_breeds=136)
    risks = predictor.predict(breed_name="German Shepherd Dog",
                              age_months=36, weight_kg=30.0)
"""

from .shufflenet_breed import (
    ShuffleNetV2Breed,
    create_shufflenet,
    load_shufflenet_checkpoint,
)

from .ghostnet_breed import (
    GhostNetBreed,
    create_ghostnet,
    load_ghostnet_checkpoint,
)

from .confidence_calibration import (
    ConfidenceCalibrator,
    TemperatureScaling,
    get_calibrator,
    calibrate_confidence,
)

from .health_risk_mlp import (
    HealthRiskMLP,
    HealthRiskPredictor,
    get_health_predictor,
    predict_health_risks,
)

__all__ = [
    # 品种识别
    "ShuffleNetV2Breed",
    "create_shufflenet",
    "load_shufflenet_checkpoint",
    "GhostNetBreed",
    "create_ghostnet",
    "load_ghostnet_checkpoint",
    # 置信度校准
    "ConfidenceCalibrator",
    "TemperatureScaling",
    "get_calibrator",
    "calibrate_confidence",
    # 健康风险
    "HealthRiskMLP",
    "HealthRiskPredictor",
    "get_health_predictor",
    "predict_health_risks",
]
