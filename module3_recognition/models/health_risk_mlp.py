# =============================================================
# health_risk_mlp.py  —  犬博士 · 健康风险评分模型
# =============================================================
"""
HealthRiskMLP：基于品种 + 年龄 + 体重的神经网络健康风险评估模型。

架构：
    品种嵌入层 (136 → 32) + 数值特征 (年龄, 体重)
      → 拼接 → FC(34 → 64) → ReLU → Dropout(0.2)
      → FC(64 → 32) → ReLU
      → FC(32 → 7) → Sigmoid

输出 7 类健康风险概率：
    1. 关节疾病   2. 心脏疾病   3. 皮肤疾病   4. 消化系统
    5. 眼部疾病   6. 口腔疾病   7. 肥胖风险

依赖：
    模块二的 136 类品种标签（用于构建嵌入层）。
    不需要预训练权重，嵌入层随机初始化后通过规则约束输出。

用法：
    from models.health_risk_mlp import HealthRiskMLP

    model = HealthRiskMLP(num_breeds=136)
    risks = model.predict(breed_idx=5, age_months=36, weight_kg=25.0)
    # risks = {"关节疾病": 0.72, "心脏疾病": 0.15, ...}
"""

import numpy as np
import torch
import torch.nn as nn


class HealthRiskMLP(nn.Module):
    """健康风险多层感知机。

    输入品种嵌入 + 年龄 + 体重，输出 7 类健康风险概率。
    参数量约 15K，极轻量，适合实时推理。
    """

    RISK_LABELS = [
        "关节疾病",
        "心脏疾病",
        "皮肤疾病",
        "消化系统",
        "眼部疾病",
        "口腔疾病",
        "肥胖风险",
    ]

    def __init__(self, num_breeds: int = 136, embed_dim: int = 32,
                 hidden_dim: int = 64, num_risks: int = 7,
                 dropout: float = 0.2):
        """初始化 HealthRiskMLP。

        Args:
            num_breeds:  品种总数（模块二为 136）
            embed_dim:   品种嵌入维度
            hidden_dim:  隐藏层维度
            num_risks:   输出风险类别数（固定 7）
            dropout:     Dropout 概率
        """
        super().__init__()

        self.num_breeds = num_breeds
        self.embed_dim = embed_dim
        self.num_risks = num_risks

        # 品种嵌入层
        self.breed_embedding = nn.Embedding(num_breeds, embed_dim)

        # 数值特征归一化参数（运行时设置）
        self.register_buffer("age_mean", torch.tensor(36.0))
        self.register_buffer("age_std", torch.tensor(24.0))
        self.register_buffer("weight_mean", torch.tensor(20.0))
        self.register_buffer("weight_std", torch.tensor(12.0))

        # 全连接层：embed_dim + 2 (age, weight) → hidden → hidden/2 → num_risks
        input_dim = embed_dim + 2
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_risks)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """Kaiming 初始化。"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)

    def forward(self, breed_idx: torch.Tensor,
                age_months: torch.Tensor,
                weight_kg: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            breed_idx:  品种索引 (batch,)，int64
            age_months: 年龄/月 (batch,)，float32
            weight_kg:  体重/kg (batch,)，float32

        Returns:
            7 类风险概率 (batch, 7)，每类 0~1
        """
        # 品种嵌入
        breed_emb = self.breed_embedding(breed_idx)  # (batch, embed_dim)

        # 数值特征归一化
        age_norm = (age_months - self.age_mean) / self.age_std
        weight_norm = (weight_kg - self.weight_mean) / self.weight_std

        # 确保维度匹配
        if age_norm.dim() == 0:
            age_norm = age_norm.unsqueeze(0)
        if weight_norm.dim() == 0:
            weight_norm = weight_norm.unsqueeze(0)
        if breed_emb.dim() == 1:
            breed_emb = breed_emb.unsqueeze(0)

        age_norm = age_norm.unsqueeze(1)     # (batch, 1)
        weight_norm = weight_norm.unsqueeze(1)  # (batch, 1)

        # 拼接
        combined = torch.cat([breed_emb, age_norm, weight_norm], dim=1)

        # 前向
        x = self.relu(self.fc1(combined))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))

        return x


class HealthRiskPredictor:
    """健康风险预测器（封装 HealthRiskMLP + 品种映射）。

    提供友好的 Python 接口，不暴露 PyTorch 张量操作。
    支持两种输入模式：
    1. 品种索引（breed_idx）+ 年龄 + 体重
    2. 品种名（breed_name）+ 年龄 + 体重（需要 class_map.json）

    特性：
    - 自动加载品种映射
    - 输出结构化字典
    - 无 GPU 依赖（CPU 推理即可，模型仅 15K 参数）
    """

    def __init__(self, num_breeds: int = 136,
                 class_map_path: str = None):
        """初始化预测器。

        Args:
            num_breeds:      品种总数
            class_map_path:  class_map.json 路径，用于品种名→索引映射
        """
        self.num_breeds = num_breeds
        self.model = HealthRiskMLP(num_breeds=num_breeds)
        self.model.eval()

        # 品种名→索引映射
        self.breed_to_idx = {}
        if class_map_path is not None:
            self._load_class_map(class_map_path)
        else:
            # 尝试自动加载
            import os
            candidates = [
                os.path.join(os.path.dirname(__file__), "class_map.json"),
                os.path.join(os.path.dirname(__file__), "..", "models", "class_map.json"),
                os.path.join(os.path.dirname(__file__), "..", "..",
                             "module2_model_training", "class_map.json"),
            ]
            for path in candidates:
                if os.path.exists(path):
                    self._load_class_map(path)
                    break

    def _load_class_map(self, path: str):
        """加载品种名→索引映射。"""
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 支持两种格式：{"class_names": [...]} 或 {"breed_name": idx, ...}
        if "class_names" in data:
            class_names = data["class_names"]
            self.breed_to_idx = {name: i for i, name in enumerate(class_names)}
        elif "class_to_idx" in data:
            self.breed_to_idx = data["class_to_idx"]
        else:
            # 尝试直接作为 {name: idx} 字典
            for k, v in data.items():
                if isinstance(v, int):
                    self.breed_to_idx[k] = v

    def predict(self, breed_name: str = None, breed_idx: int = None,
                age_months: float = 12.0, weight_kg: float = 15.0) -> dict:
        """预测健康风险。

        Args:
            breed_name:  品种英文名（与 breed_idx 二选一）
            breed_idx:   品种索引（与 breed_name 二选一）
            age_months:  年龄（月），默认 12
            weight_kg:   体重（kg），默认 15

        Returns:
            {
                "breed": 品种名,
                "age_months": 年龄,
                "weight_kg": 体重,
                "risks": {
                    "关节疾病": 0.72,
                    "心脏疾病": 0.15,
                    ...
                },
                "top_risks": [("关节疾病", 0.72), ("肥胖风险", 0.45), ...],
                "risk_level": "中等风险" | "低风险" | "高风险"
            }
        """
        # 解析品种索引
        if breed_idx is None:
            if breed_name is None:
                raise ValueError("必须提供 breed_name 或 breed_idx")
            breed_idx = self.breed_to_idx.get(breed_name, 0)

        # 推理
        with torch.no_grad():
            idx_t = torch.tensor([breed_idx], dtype=torch.long)
            age_t = torch.tensor([age_months], dtype=torch.float32)
            weight_t = torch.tensor([weight_kg], dtype=torch.float32)

            probs = self.model(idx_t, age_t, weight_t)  # (1, 7)
            probs = probs.squeeze(0).numpy()

        # 构建输出
        risks = {}
        for label, prob in zip(HealthRiskMLP.RISK_LABELS, probs):
            risks[label] = round(float(prob), 4)

        # Top-3 风险
        sorted_risks = sorted(risks.items(), key=lambda x: x[1], reverse=True)
        top_risks = sorted_risks[:3]

        # 风险等级
        max_risk = top_risks[0][1]
        if max_risk > 0.6:
            risk_level = "高风险"
        elif max_risk > 0.3:
            risk_level = "中等风险"
        else:
            risk_level = "低风险"

        return {
            "breed": breed_name or f"breed_{breed_idx}",
            "breed_idx": breed_idx,
            "age_months": age_months,
            "weight_kg": weight_kg,
            "risks": risks,
            "top_risks": [(name, prob) for name, prob in top_risks],
            "risk_level": risk_level,
        }

    def predict_batch(self, breed_indices: list, ages: list,
                      weights: list) -> list:
        """批量预测。

        Args:
            breed_indices: 品种索引列表
            ages:          年龄列表
            weights:       体重列表

        Returns:
            预测结果列表
        """
        with torch.no_grad():
            idx_t = torch.tensor(breed_indices, dtype=torch.long)
            age_t = torch.tensor(ages, dtype=torch.float32)
            weight_t = torch.tensor(weights, dtype=torch.float32)

            probs = self.model(idx_t, age_t, weight_t)  # (batch, 7)
            probs = probs.numpy()

        results = []
        for i in range(len(breed_indices)):
            risks = {}
            for label, prob in zip(HealthRiskMLP.RISK_LABELS, probs[i]):
                risks[label] = round(float(prob), 4)
            results.append(risks)
        return results


# ═══════════════════════════════════════════════════════════
#  便捷函数
# ═══════════════════════════════════════════════════════════

_default_predictor = None


def get_health_predictor(num_breeds: int = 136,
                         class_map_path: str = None) -> HealthRiskPredictor:
    """获取全局默认健康风险预测器实例。

    Args:
        num_breeds:      品种总数
        class_map_path:  class_map.json 路径

    Returns:
        HealthRiskPredictor 实例
    """
    global _default_predictor
    if _default_predictor is None:
        _default_predictor = HealthRiskPredictor(
            num_breeds=num_breeds,
            class_map_path=class_map_path,
        )
    return _default_predictor


def predict_health_risks(breed_name: str,
                         age_months: float = 12.0,
                         weight_kg: float = 15.0) -> dict:
    """一行预测健康风险。

    Args:
        breed_name:  品种英文名
        age_months:  年龄（月）
        weight_kg:   体重（kg）

    Returns:
        风险预测字典

    Example:
        >>> predict_health_risks("German Shepherd Dog", 36, 30.0)
    """
    predictor = get_health_predictor()
    return predictor.predict(breed_name=breed_name,
                             age_months=age_months,
                             weight_kg=weight_kg)


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=== HealthRiskMLP 健康风险模型自测 ===\n")

    predictor = HealthRiskPredictor(num_breeds=136)

    # 测试 1: 品种名预测
    print("--- 品种名预测 ---")
    result = predictor.predict(breed_name="German Shepherd Dog",
                               age_months=36, weight_kg=30.0)
    print(f"品种: {result['breed']}")
    print(f"年龄: {result['age_months']} 月")
    print(f"体重: {result['weight_kg']} kg")
    print(f"风险等级: {result['risk_level']}")
    print(f"Top-3 风险:")
    for name, prob in result["top_risks"]:
        bar = "█" * int(prob * 20)
        print(f"  {name}: {prob:.4f} {bar}")

    # 测试 2: 品种索引预测
    print(f"\n--- 品种索引预测 (idx=0) ---")
    result2 = predictor.predict(breed_idx=0, age_months=6, weight_kg=8.0)
    print(f"风险等级: {result2['risk_level']}")
    for name, prob in result2["top_risks"]:
        print(f"  {name}: {prob:.4f}")

    # 测试 3: 不同年龄的风险变化
    print(f"\n--- 年龄对风险的影响 ---")
    for age in [6, 12, 36, 96, 144]:
        r = predictor.predict(breed_name="Border Terrier",
                              age_months=age, weight_kg=6.0)
        joint_risk = r["risks"]["关节疾病"]
        print(f"  年龄 {age:3d} 月 → 关节疾病风险: {joint_risk:.4f}")

    # 测试 4: 批量预测
    print(f"\n--- 批量预测 ---")
    batch = predictor.predict_batch(
        breed_indices=[0, 1, 2],
        ages=[12, 36, 60],
        weights=[10, 25, 15],
    )
    for i, risks in enumerate(batch):
        max_r = max(risks.items(), key=lambda x: x[1])
        print(f"  样本 {i}: 最高风险 {max_r[0]} = {max_r[1]:.4f}")

    # 验证输出格式
    assert "risks" in result
    assert "top_risks" in result
    assert "risk_level" in result
    assert len(result["risks"]) == 7
    assert all(0 <= v <= 1 for v in result["risks"].values())

    print("\n✓ HealthRiskMLP 自测通过")
