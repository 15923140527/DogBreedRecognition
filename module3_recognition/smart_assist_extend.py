# =============================================================
# smart_assist_extend.py  —  犬博士 · 智能辅助扩展
# =============================================================
"""
智能辅助扩展模块：支持宠物年龄阶段分类、体型分析、健康状态初步判断。
可结合规则算法或轻量神经网络实现。

核心功能：
  1. 年龄阶段分类 — 基于月龄自动划分为 5 个阶段
  2. 体型分析 — 结合品种标准体重范围，评估当前体型状态
  3. 健康状态初步判断 — 基于年龄+体型+品种风险因子的规则引擎

数据来源：breeds_data.json（136 品种完整百科）
算法：规则算法（if-else 决策树）+ 轻量 MLP 辅助

用法：
    from smart_assist_extend import SmartAssistExtend

    ext = SmartAssistExtend()
    result = ext.analyze("Border Terrier", age_months=18, weight_kg=6.5)
"""

import json
import os
import re
from typing import Dict, Optional, List, Tuple


class SmartAssistExtend:
    """智能辅助扩展分析器。

    基于品种百科数据 + 用户输入参数（年龄/体重），进行：
    - 年龄阶段分类
    - 体型分析（与品种标准对比）
    - 健康状态初步判断（规则引擎 + MLP）
    """

    def __init__(self):
        self._breed_data: Optional[Dict] = None
        self._mlp_predictor = None

    # ── 数据加载 ──
    def _load_breed_data(self) -> Dict:
        if self._breed_data is None:
            json_path = os.path.join(os.path.dirname(__file__), "breeds_data.json")
            with open(json_path, "r", encoding="utf-8") as f:
                self._breed_data = json.load(f)
        return self._breed_data

    # ── 年龄阶段分类 ──
    @staticmethod
    def classify_age_stage(age_months: int) -> Dict:
        """根据月龄划分年龄阶段。

        返回阶段名称、关键特征、护理要点。
        """
        if age_months < 3:
            stage = "新生期"
            key = "newborn"
            features = [
                "视觉听觉尚未完全发育",
                "完全依赖母乳/代乳品",
                "体温调节能力弱",
            ]
            care = [
                "保持环境温度 28-32°C",
                "每 2-3 小时喂食一次",
                "刺激排便（母犬舔舐/温湿棉球）",
                "避免接触外界病原体",
            ]
        elif age_months < 12:
            stage = "幼犬期"
            key = "puppy"
            features = [
                "快速生长发育期",
                "乳牙更换为恒牙（3-6 月龄）",
                "社会化关键窗口期（3-16 周龄）",
                "免疫系统逐步成熟",
            ]
            care = [
                "完成基础疫苗接种",
                "社会化训练：接触不同人/动物/环境",
                "幼犬专用粮，每日 3-4 餐",
                "避免剧烈跳跃（保护关节骨骺）",
                "开始基础服从训练",
            ]
        elif age_months < 24:
            stage = "青年期"
            key = "adolescent"
            features = [
                "性成熟期，可能出现行为变化",
                "骨骼基本定型但肌肉仍在发育",
                "精力旺盛，需要大量运动消耗",
                "可能出现叛逆行为（挑战主人权威）",
            ]
            care = [
                "考虑绝育/去势（咨询兽医）",
                "每日充足运动（品种相关）",
                "巩固服从训练，增加难度",
                "过渡至成犬粮",
                "年度体检 + 口腔护理",
            ]
        elif age_months < 84:
            stage = "成年期"
            key = "adult"
            features = [
                "身体完全成熟，状态稳定",
                "代谢率逐渐下降（5 岁后明显）",
                "行为模式固化",
                "牙结石/肥胖风险开始上升",
            ]
            care = [
                "保持运动规律，监测体重",
                "成犬粮每日 2 餐",
                "年度体检 + 口腔清洁",
                "定期驱虫（每 3-6 月）",
                "关注关节健康（中大型犬）",
            ]
        else:
            stage = "老年期"
            key = "senior"
            features = [
                "代谢率显著下降",
                "感官退化（视力/听力/嗅觉）",
                "关节退化，活动能力下降",
                "免疫力下降，慢性病风险上升",
            ]
            care = [
                "每半年体检一次",
                "老年犬专用粮，控制热量",
                "降低运动强度，增加频率",
                "添加关节保护剂（葡萄糖胺/软骨素）",
                "保持环境温暖舒适，防滑地面",
                "关注认知功能变化",
            ]

        return {
            "age_months": age_months,
            "stage": stage,
            "stage_key": key,
            "features": features,
            "care_points": care,
        }

    # ── 体型分析 ──
    @staticmethod
    def analyze_body_type(weight_kg: float, w_min: float, w_max: float,
                          size_cn: str) -> Dict:
        """根据体重与品种标准范围对比，进行体型分析。

        Args:
            weight_kg: 当前体重（kg）
            w_min:     品种标准体重下限
            w_max:     品种标准体重上限
            size_cn:   中文体型描述（如"中型犬"）

        Returns:
            体型分析结果，含等级、描述、建议
        """
        ideal_mid = (w_min + w_max) / 2
        ratio = weight_kg / ideal_mid if ideal_mid > 0 else 1.0

        if ratio < 0.80:
            level = "严重偏瘦"
            color = "#E74C3C"  # 红色
            description = (
                f"当前体重 {weight_kg}kg，远低于 {size_cn}标准范围 "
                f"{w_min}-{w_max}kg（仅为标准体重的 {ratio:.0%}）。"
            )
            advice = [
                "立即就医排查潜在疾病（寄生虫/消化吸收障碍/代谢病）",
                "增加高蛋白高热量食物摄入",
                "分多次喂食，监测体重变化",
                "记录饮食量和排便情况供兽医参考",
            ]
        elif ratio < 0.90:
            level = "偏瘦"
            color = "#F39C12"  # 橙色
            description = (
                f"当前体重 {weight_kg}kg，略低于 {size_cn}标准范围 "
                f"{w_min}-{w_max}kg（约为标准体重的 {ratio:.0%}）。"
            )
            advice = [
                "适当增加每日喂食量 10-20%",
                "检查是否有体内寄生虫",
                "增加高营养密度食物",
                "2 周后复称体重评估效果",
            ]
        elif ratio <= 1.10:
            level = "标准"
            color = "#27AE60"  # 绿色
            description = (
                f"当前体重 {weight_kg}kg，在 {size_cn}标准范围 "
                f"{w_min}-{w_max}kg 内，体型健康。"
            )
            advice = [
                "保持现有饮食和运动习惯",
                "每月称重一次，关注变化趋势",
                "继续年度体检",
            ]
        elif ratio <= 1.25:
            level = "偏胖"
            color = "#F39C12"  # 橙色
            description = (
                f"当前体重 {weight_kg}kg，超出 {size_cn}标准范围 "
                f"{w_min}-{w_max}kg（约为标准体重的 {ratio:.0%}）。"
            )
            advice = [
                "减少每日喂食量 10-15%",
                "增加运动时长和强度",
                "停喂高热量零食/人类食物",
                "改用低脂/体重控制配方粮",
            ]
        else:
            level = "严重偏胖"
            color = "#E74C3C"  # 红色
            description = (
                f"当前体重 {weight_kg}kg，严重超出 {size_cn}标准范围 "
                f"{w_min}-{w_max}kg（为标准体重的 {ratio:.0%}）。"
            )
            advice = [
                "立即就医，制定专业减重计划",
                f"目标体重：{w_min}-{w_max}kg",
                "严格限制热量摄入",
                "低冲击运动（游泳/慢走）保护关节",
                "监测血糖/血脂/关节状态",
            ]

        return {
            "level": level,
            "color": color,
            "weight_kg": weight_kg,
            "standard_range": f"{w_min}-{w_max} kg",
            "size_cn": size_cn,
            "ratio": round(ratio, 2),
            "description": description,
            "advice": advice,
        }

    # ── 健康状态初步判断 ──
    def assess_health(self, breed_en: str, age_months: int,
                       weight_kg: float) -> Dict:
        """结合品种风险 + 年龄 + 体型进行健康状态初步判断。

        使用规则算法（非深度学习）做初步评估：
        - 年龄相关风险（幼犬传染病/老年慢性病）
        - 体型相关风险（肥胖/消瘦并发症）
        - 品种遗传病风险（从知识库读取）
        """
        breed_data = self._load_breed_data()
        breed_info = breed_data.get(breed_en)

        if breed_info is None:
            # 模糊匹配
            breed_lower = breed_en.lower().strip()
            for key in breed_data:
                if key.lower() == breed_lower:
                    breed_info = breed_data[key]
                    break

        if breed_info is None:
            breed_info = {}

        size_cn = breed_info.get("size", "中型犬")
        breed_risks = breed_info.get("health_risks", [])
        w_min, w_max = self._parse_weight(breed_info.get("weight", "10-25 kg"))

        # 体型评估
        body = self.analyze_body_type(weight_kg, w_min, w_max, size_cn)

        # 综合健康等级（规则算法）
        risk_level = "低"
        risk_factors = []
        risk_details = []

        # 1. 年龄相关风险
        if age_months < 3:
            risk_factors.append("新生期免疫脆弱")
            risk_details.append("免疫系统尚未成熟，易感染犬瘟/细小等传染病")
            risk_level = "高"
        elif age_months < 6:
            risk_factors.append("幼犬传染病风险")
            risk_details.append("疫苗接种未完成，外出需谨慎")
            risk_level = "中"
        elif age_months >= 84:
            risk_factors.append("老年退行性变化")
            risk_details.append("器官功能衰退，慢性病风险上升，建议每半年体检")
            if risk_level == "低":
                risk_level = "中"

        # 2. 体型相关风险
        if body["level"] in ("严重偏瘦", "严重偏胖"):
            risk_factors.append(f"体重异常（{body['level']}）")
            risk_details.append(body["description"])
            if risk_level != "高":
                risk_level = "高"
        elif body["level"] in ("偏瘦", "偏胖"):
            risk_factors.append(f"体重偏离标准（{body['level']}）")
            risk_details.append(body["description"])
            if risk_level == "低":
                risk_level = "中"

        # 3. 品种遗传风险
        for risk in breed_risks:
            risk_factors.append(f"品种易感: {risk}")
            risk_details.append(f"{breed_info.get('name_cn', breed_en)}的常见遗传/易感疾病: {risk}")
            if risk_level == "低":
                risk_level = "中"

        # 4. MLP 辅助评估（如有）
        mlp_result = self._call_mlp(breed_en, age_months, weight_kg)
        if mlp_result.get("enabled") and mlp_result.get("risk_level"):
            mlp_level = mlp_result["risk_level"]
            # 取更高级别
            level_order = {"低": 0, "中": 1, "高": 2}
            if level_order.get(mlp_level, 0) > level_order.get(risk_level, 0):
                risk_level = mlp_level
            for r in mlp_result.get("top_risks", []):
                risk_details.append(f"[MLP预测] {r}")

        # 综合建议
        general_advice = []
        if risk_level == "高":
            general_advice = [
                "⚠️ 建议近期就医做全面检查",
                "按兽医建议调整饮食和运动方案",
                "定期监测相关指标变化",
            ]
        elif risk_level == "中":
            general_advice = [
                "建议近期安排体检",
                "关注相关风险因素的早期症状",
                "保持良好生活习惯",
            ]
        else:
            general_advice = [
                "✅ 当前状态良好",
                "保持现有饮食和运动习惯",
                "年度体检即可",
            ]

        return {
            "risk_level": risk_level,
            "risk_level_color": {"高": "#E74C3C", "中": "#F39C12", "低": "#27AE60"}.get(risk_level, "#666"),
            "risk_factors": risk_factors,
            "risk_details": risk_details,
            "general_advice": general_advice,
            "mlp_enabled": mlp_result.get("enabled", False),
        }

    # ── 主 API：analyze ──
    def analyze(self, breed_en: str, age_months: int = 12,
                weight_kg: Optional[float] = None) -> Dict:
        """智能辅助扩展分析（主入口）。

        Args:
            breed_en:    英文品种名
            age_months:  狗狗年龄（月），默认 12
            weight_kg:   体重（kg），默认取品种标准体重中位数

        Returns:
            {
                "breed_cn":      品种中文名,
                "breed_info":    品种百科数据,
                "age_stage":     年龄阶段分析,
                "body_type":     体型分析,
                "health_assessment": 健康状态判断,
            }
        """
        breed_data = self._load_breed_data()
        breed_info = breed_data.get(breed_en)

        if breed_info is None:
            breed_lower = breed_en.lower().strip()
            for key in breed_data:
                if key.lower() == breed_lower:
                    breed_info = breed_data[key]
                    breed_en = key
                    break

        if breed_info is None:
            breed_info = {
                "name_cn": breed_en,
                "name_en": breed_en,
                "size": "中型犬",
                "weight": "10-25 kg",
                "health_risks": [],
            }

        w_min, w_max = self._parse_weight(breed_info.get("weight", "10-25 kg"))
        if weight_kg is None:
            weight_kg = round((w_min + w_max) / 2, 1)

        # 年龄阶段分类
        age_stage = self.classify_age_stage(age_months)

        # 体型分析
        body_type = self.analyze_body_type(
            weight_kg, w_min, w_max, breed_info.get("size", "中型犬"))

        # 健康状态判断
        health = self.assess_health(breed_en, age_months, weight_kg)

        return {
            "breed_cn": breed_info.get("name_cn", breed_en),
            "breed_en": breed_en,
            "breed_info": breed_info,
            "age_stage": age_stage,
            "body_type": body_type,
            "health_assessment": health,
        }

    # ── 辅助方法 ──
    @staticmethod
    def _parse_weight(weight_str: str) -> Tuple[float, float]:
        nums = re.findall(r"[\d.]+", weight_str)
        if len(nums) >= 2:
            return float(nums[0]), float(nums[1])
        if len(nums) == 1:
            return float(nums[0]) - 2, float(nums[0]) + 2
        return 10, 25

    def _call_mlp(self, breed_en: str, age_months: float,
                  weight_kg: float) -> dict:
        """调用 MLP 健康风险预测（惰性加载）。"""
        if self._mlp_predictor is None:
            try:
                from models.health_risk_mlp import HealthRiskPredictor
                class_map = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "models", "class_map.json")
                self._mlp_predictor = HealthRiskPredictor(
                    num_breeds=136,
                    class_map_path=class_map if os.path.exists(class_map) else None,
                )
            except Exception:
                self._mlp_predictor = False

        if self._mlp_predictor is False or self._mlp_predictor is None:
            return {"enabled": False}

        try:
            result = self._mlp_predictor.predict(
                breed_name=breed_en,
                age_months=float(age_months),
                weight_kg=float(weight_kg),
            )
            return {
                "enabled": True,
                "risks": result["risks"],
                "top_risks": result["top_risks"],
                "risk_level": result["risk_level"],
            }
        except Exception:
            return {"enabled": False}


# ═══════════════════════════════════════════════════════════
#  格式化输出
# ═══════════════════════════════════════════════════════════

def format_extend_result(result: Dict) -> str:
    """将智能辅助扩展结果格式化为可读文本。"""
    age = result["age_stage"]
    body = result["body_type"]
    health = result["health_assessment"]

    lines = [
        f"╔══════════════════════════════════════════════╗",
        f"║  智能辅助扩展 · {result['breed_cn']} ({result['breed_en']})",
        f"╚══════════════════════════════════════════════╝",
        f"",
        f"━━━ 年龄阶段分类 ━━━",
        f"  当前阶段: {age['stage']}（{age['age_months']} 月龄）",
        f"",
        f"  阶段特征:",
    ]
    for f in age["features"]:
        lines.append(f"    · {f}")

    lines.append(f"")
    lines.append(f"  阶段护理要点:")
    for c in age["care_points"]:
        lines.append(f"    · {c}")

    lines.extend([
        f"",
        f"━━━ 体型分析 ━━━",
        f"  评估结果: {body['level']}",
        f"  当前体重: {body['weight_kg']} kg",
        f"  标准范围: {body['standard_range']}（{body['size_cn']}）",
        f"  体重比例: {body['ratio']:.0%}",
        f"  {body['description']}",
        f"",
        f"  调整建议:",
    ])
    for a in body["advice"]:
        lines.append(f"    · {a}")

    lines.extend([
        f"",
        f"━━━ 健康状态初步判断 ━━━",
        f"  综合风险等级: {health['risk_level']}",
    ])
    if health["risk_factors"]:
        lines.append(f"  风险因素:")
        for r in health["risk_factors"]:
            lines.append(f"    ⚠ {r}")
    lines.append(f"")
    lines.append(f"  综合建议:")
    for a in health["general_advice"]:
        lines.append(f"    · {a}")
    if health.get("mlp_enabled"):
        lines.append(f"    · [MLP辅助] 神经网络模型已参与评估")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    ext = SmartAssistExtend()

    test_cases = [
        ("Chihuahua", 2, 0.3),              # 新生期，严重偏瘦
        ("Border Terrier", 18, 6.5),         # 青年期，标准
        ("Golden Retriever", 48, 42.0),      # 成年期，偏胖
        ("German Shepherd Dog", 96, 45.0),   # 老年期，偏胖
        ("Wolfhound", 120, 52.0),            # 老年期，标准
    ]

    for breed, age, weight in test_cases:
        result = ext.analyze(breed, age_months=age, weight_kg=weight)
        print(format_extend_result(result))
        print()
        print("=" * 50)
        print()
