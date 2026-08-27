# =============================================================
# smart_assist.py  —  犬博士 · 智能养护
# =============================================================
"""
智能养护模块：根据品种特性 + 年龄 + 体重，生成差异化养护方案。
支持：年龄阶段分类、体型分析、健康状态初步判断、个性化护理建议。

数据来源：breeds_data.json（136 品种完整百科）
轻量规则算法：品种分组 → 性格 → 被毛 → 体型 → 年龄阶段，逐层匹配

用法：
    from smart_assist import generate_care_plan

    plan = generate_care_plan("Border Terrier", age_months=18, weight_kg=6.5)
    print(plan["age_stage"])        # 青年期
    print(plan["health_check"])     # 健康状态
    print(plan["care_tips"])        # 护理要点（品种差异化）
"""

import json
import os
import re
from typing import Dict, Optional, List, Tuple

# ═══════════════════════════════════════════════════════════
#  数据加载（惰性加载）
# ═══════════════════════════════════════════════════════════

_BREED_DATA: Optional[Dict] = None
_JSON_PATH = os.path.join(os.path.dirname(__file__), "breeds_data.json")


def _load_breed_data() -> Dict:
    global _BREED_DATA
    if _BREED_DATA is None:
        with open(_JSON_PATH, "r", encoding="utf-8") as f:
            _BREED_DATA = json.load(f)
    return _BREED_DATA


def _parse_weight_range(weight_str: str) -> Tuple[float, float]:
    """解析体重字符串为 (min, max) kg。"""
    nums = re.findall(r"[\d.]+", weight_str)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]) - 2, float(nums[0]) + 2
    return 10, 25  # fallback


def _parse_exercise_level(exercise_str: str) -> str:
    """从运动量描述中提取等级。"""
    s = exercise_str.lower()
    if "高" in s or "1小时" in s or "2小时" in s or "以上" in s:
        return "high"
    if "低" in s or "15" in s or "20" in s:
        return "low"
    return "medium"


# ═══════════════════════════════════════════════════════════
#  体型分类（归一化）
# ═══════════════════════════════════════════════════════════

_SIZE_MAP = {
    "超小型犬": "small",
    "小型犬": "small",
    "中小型犬": "small",
    "中型犬": "medium",
    "中大型犬": "large",
    "大型犬": "large",
    "巨型犬": "large",
    "三种体型": "medium",
    "不确定": "medium",
}


def _normalize_size(size_cn: str) -> str:
    return _SIZE_MAP.get(size_cn, "medium")


# ═══════════════════════════════════════════════════════════
#  年龄阶段
# ═══════════════════════════════════════════════════════════

def _get_age_stage(age_months: int) -> Tuple[str, str]:
    """返回 (中文阶段, 英文key)。"""
    if age_months < 3:
        return "新生期", "newborn"
    elif age_months < 12:
        return "幼犬期", "puppy"
    elif age_months < 24:
        return "青年期", "adolescent"
    elif age_months < 84:
        return "成年期", "adult"
    else:
        return "老年期", "senior"


# ═══════════════════════════════════════════════════════════
#  体型评估
# ═══════════════════════════════════════════════════════════

def _evaluate_body_condition(weight_kg: float,
                              w_min: float,
                              w_max: float,
                              size: str) -> Dict:
    """评估体重是否在健康范围内，返回详细描述。"""
    ideal_mid = (w_min + w_max) / 2
    ratio = weight_kg / ideal_mid if ideal_mid > 0 else 1.0

    if ratio < 0.80:
        return {
            "status": "偏瘦",
            "level": "warning",
            "message": f"体重 {weight_kg}kg 低于标准范围 {w_min}-{w_max}kg，建议增加营养摄入并就医排查",
        }
    elif ratio < 0.90:
        return {
            "status": "略瘦",
            "level": "info",
            "message": f"体重 {weight_kg}kg 略低于标准，可适当增加喂食量",
        }
    elif ratio <= 1.10:
        return {
            "status": "标准",
            "level": "good",
            "message": f"体重 {weight_kg}kg 在标准范围 {w_min}-{w_max}kg 内，体态健康",
        }
    elif ratio <= 1.25:
        return {
            "status": "略胖",
            "level": "info",
            "message": f"体重 {weight_kg}kg 略超标准，建议控制饮食并增加运动",
        }
    else:
        return {
            "status": "偏胖",
            "level": "warning",
            "message": f"体重 {weight_kg}kg 超出标准范围 {w_min}-{w_max}kg，建议就医评估并制定减重计划",
        }


# ═══════════════════════════════════════════════════════════
#  差异化护理建议（结合品种特性）
# ═══════════════════════════════════════════════════════════

def _get_care_tips(age_stage_key: str, breed_info: Dict,
                   size: str, exercise_level: str) -> List[str]:
    """生成品种特异性护理建议。

    结合：年龄阶段 + 品种分组 + 被毛类型 + 运动需求 + 训练难度
    """
    group = breed_info.get("group", "")
    coat = breed_info.get("coat", "")
    temperament = breed_info.get("temperament", "")
    trainability = breed_info.get("trainability", "")

    # ── 通用基础护理 ──
    tips = []

    # 被毛护理（品种差异大）
    if "双层" in coat or "厚密" in coat:
        tips.append(f"【被毛】{coat}，需每周梳毛 2-3 次，换毛季每日梳理")
    elif "刚毛" in coat or "粗硬" in coat:
        tips.append(f"【被毛】{coat}，需定期拔毛（每 3-6 月一次），保持毛发质感")
    elif "长毛" in coat and "短毛" not in coat:
        tips.append(f"【被毛】{coat}，需每日梳毛防止打结，定期修剪")
    elif "短毛" in coat:
        tips.append(f"【被毛】{coat}，易于打理，每周梳毛 1 次即可")
    else:
        tips.append(f"【被毛】{coat}，保持定期梳理和清洁")

    # 运动建议（品种差异大）
    if exercise_level == "high":
        tips.append("【运动】高能量品种，每日需 1-2 小时运动（跑步/飞盘/敏捷训练）")
    elif exercise_level == "low":
        tips.append("【运动】低运动需求，每日 15-30 分钟散步即可，注意防暑防寒")
    else:
        tips.append("【运动】中等运动量，每日 30-60 分钟（散步+游戏）")

    # 训练建议（结合性格）
    if "固执" in temperament or "独立" in temperament:
        tips.append("【训练】独立性强，需耐心+正向激励，避免惩罚式训练")
    elif "聪明" in temperament or "易训" in trainability:
        tips.append("【训练】聪明易训，可尝试进阶指令和趣味游戏")
    else:
        tips.append("【训练】保持规律训练，正向强化为主")

    # 分组特性
    if "牧羊" in group:
        tips.append("【天性】牧羊本能强，适合敏捷训练和飞盘，避免追逐车辆")
    elif "狩猎" in group or "梗犬" in group:
        tips.append("【天性】狩猎/追踪本能强，户外需牵绳，庭院需围栏")
    elif "工作" in group:
        tips.append('【天性】工作欲望强，需有明确"任务"避免无聊破坏行为')
    elif "运动" in group:
        tips.append("【天性】乐于配合，适合水上运动和寻回游戏")

    # 年龄阶段专项
    if age_stage_key == "puppy":
        tips.append("【阶段】社会化关键期：接触不同人/环境/声音，完成基础疫苗")
        tips.append("【阶段】每日 3-4 餐，幼犬专用粮，6 月龄前避免剧烈跳跃")
    elif age_stage_key == "adolescent":
        tips.append("【阶段】精力旺盛期，加强运动消耗，巩固服从训练")
        tips.append("【阶段】每日 2-3 餐，可过渡至成犬粮")
    elif age_stage_key == "adult":
        tips.append("【阶段】稳定期，保持运动规律，年度体检 + 口腔清洁")
        tips.append("【阶段】每日 2 餐，监测体重防肥胖")
    elif age_stage_key == "senior":
        tips.append("【阶段】老年期：降低运动强度，增加散步频率，关节护理")
        tips.append("【阶段】每半年体检一次，关注视力/听力/牙齿变化")

    return tips


# ═══════════════════════════════════════════════════════════
#  饮食建议（结合品种体型 + 年龄）
# ═══════════════════════════════════════════════════════════

def _get_diet_advice(age_stage_key: str, size: str,
                      weight_kg: float, breed_info: Dict) -> str:
    """根据体型和年龄阶段生成饮食建议。"""
    size_diets = {
        "small": {
            "newborn":     "羊奶粉 + 幼犬奶糕，每日 4-6 次少量",
            "puppy":       "小型犬幼犬粮 60-120g/天，分 3-4 餐",
            "adolescent":  "小型犬成犬粮 80-150g/天，分 2-3 餐",
            "adult":       "小型犬成犬粮 80-150g/天，分 2 餐",
            "senior":      "小型犬老年粮 60-120g/天，分 2 餐，可添加关节保健品",
        },
        "medium": {
            "newborn":     "羊奶粉 + 幼犬奶糕，每日 4-6 次少量",
            "puppy":       "中型犬幼犬粮 150-300g/天，分 3-4 餐",
            "adolescent":  "中型犬成犬粮 250-450g/天，分 2-3 餐",
            "adult":       "中型犬成犬粮 250-450g/天，分 2 餐",
            "senior":      "中型犬老年粮 200-400g/天，分 2 餐，控制热量",
        },
        "large": {
            "newborn":     "羊奶粉 + 幼犬奶糕，每日 4-6 次少量",
            "puppy":       "大型犬幼犬粮 300-600g/天，分 3-4 餐（控制生长速度）",
            "adolescent":  "大型犬成犬粮 500-800g/天，分 2-3 餐",
            "adult":       "大型犬成犬粮 500-800g/天，分 2 餐",
            "senior":      "大型犬老年粮 400-700g/天，分 2 餐，必加关节保护剂",
        },
    }
    return size_diets.get(size, size_diets["medium"]).get(
        age_stage_key, size_diets["medium"]["adult"])


# ═══════════════════════════════════════════════════════════
#  疫苗建议
# ═══════════════════════════════════════════════════════════

def _get_vaccine_schedule(age_stage_key: str) -> List[str]:
    schedules = {
        "newborn": [
            "首免：犬瘟 + 细小 + 传染性肝炎（6-8 周龄）",
            "二免：同上 + 副流感（10-12 周龄）",
            "体外驱虫：2 周龄起每 2 周一次",
        ],
        "puppy": [
            "三免：犬瘟+细小+肝炎+副流感+钩端螺旋体（14-16 周龄）",
            "狂犬病疫苗（3 月龄以上，每年一次）",
            "体内驱虫：每月一次至 6 月龄",
        ],
        "adolescent": [
            "年度加强：犬瘟 + 细小 + 肝炎 + 副流感",
            "狂犬病疫苗（每年一次）",
            "钩端螺旋体疫苗（视地区风险）",
        ],
        "adult": [
            "年度加强：核心疫苗",
            "狂犬病疫苗（每年 / 每三年一次）",
            "钩端螺旋体 + 窝咳疫苗（按需）",
        ],
        "senior": [
            "年度加强：核心疫苗",
            "狂犬病疫苗",
            "建议体检后评估疫苗需求（老年犬免疫力下降）",
        ],
    }
    return schedules.get(age_stage_key, schedules["adult"])


# ═══════════════════════════════════════════════════════════
#  主 API：generate_care_plan
# ═══════════════════════════════════════════════════════════

def generate_care_plan(breed_en: str,
                       age_months: int = 12,
                       weight_kg: Optional[float] = None) -> Dict:
    """智能养护方案生成（核心 API）。

    根据品种百科数据 + 年龄 + 体重，生成个性化养护方案：
    - 年龄阶段分类（新生/幼犬/青年/成年/老年）
    - 体型分析与健康状态判断
    - 品种差异化护理建议（被毛/运动/训练/天性）
    - 疫苗计划 + 饮食方案

    Args:
        breed_en:    英文品种名
        age_months:  狗狗年龄（月），默认 12（1岁）
        weight_kg:   体重（kg），默认取品种标准体重中位数

    Returns:
        {
            "breed":         品种名,
            "breed_cn":      品种中文名,
            "breed_info":    {品种百科数据},
            "age_months":    年龄月数,
            "age_stage":     年龄阶段中文,
            "age_stage_key": 年龄阶段key,
            "size":          归一化体型(small/medium/large),
            "size_cn":       中文体型,
            "weight_kg":     体重,
            "weight_range":  "min-max kg",
            "body_condition": {体型评估},
            "health_check":   {健康综合},
            "vaccine_advice": [疫苗建议],
            "care_tips":      [护理要点],
            "diet_advice":    饮食建议,
        }
    """
    # ── 获取品种数据 ──
    breed_data = _load_breed_data()
    breed_info = breed_data.get(breed_en)

    if breed_info is None:
        # fallback：模糊匹配
        breed_lower = breed_en.lower().strip()
        for key in breed_data:
            if key.lower() == breed_lower:
                breed_info = breed_data[key]
                breed_en = key
                break

    if breed_info is None:
        # 完全找不到，使用默认值
        breed_info = {
            "name_cn": breed_en,
            "name_en": breed_en,
            "group": "未知",
            "size": "中型犬",
            "weight": "10-25 kg",
            "coat": "短毛",
            "temperament": "未知",
            "exercise": "中等运动量，每天30-60分钟",
            "trainability": "中等",
            "health_risks": [],
        }

    # ── 解析基础数据 ──
    size_cn = breed_info.get("size", "中型犬")
    size = _normalize_size(size_cn)
    w_min, w_max = _parse_weight_range(breed_info.get("weight", "10-25 kg"))
    exercise_level = _parse_exercise_level(breed_info.get("exercise", ""))

    if weight_kg is None:
        weight_kg = round((w_min + w_max) / 2, 1)

    # ── 年龄阶段 ──
    age_stage_cn, age_stage_key = _get_age_stage(age_months)

    # ── 体型评估 ──
    body_condition = _evaluate_body_condition(weight_kg, w_min, w_max, size)

    # ── 健康综合 ──
    health_check = {
        "status": body_condition["status"],
        "level": body_condition["level"],
        "message": body_condition["message"],
        "weight_range": f"{w_min}-{w_max} kg",
        "breed_risks": breed_info.get("health_risks", []),
        "mlp_risks": _get_mlp_health_risks(breed_en, age_months, weight_kg),
    }

    # ── 各模块建议 ──
    vaccine_advice = _get_vaccine_schedule(age_stage_key)
    care_tips = _get_care_tips(age_stage_key, breed_info, size, exercise_level)
    diet_advice = _get_diet_advice(age_stage_key, size, weight_kg, breed_info)

    return {
        "breed": breed_en,
        "breed_cn": breed_info.get("name_cn", breed_en),
        "breed_info": breed_info,
        "age_months": age_months,
        "age_stage": age_stage_cn,
        "age_stage_key": age_stage_key,
        "size": size,
        "size_cn": size_cn,
        "weight_kg": weight_kg,
        "weight_range": f"{w_min}-{w_max} kg",
        "body_condition": body_condition,
        "health_check": health_check,
        "vaccine_advice": vaccine_advice,
        "care_tips": care_tips,
        "diet_advice": diet_advice,
    }


# ═══════════════════════════════════════════════════════════
#  格式化输出
# ═══════════════════════════════════════════════════════════

def format_care_plan(plan: Dict) -> str:
    """将养护方案格式化为可读文本。"""
    lines = [
        f"╔══════════════════════════════════════════════╗",
        f"║  智能养护方案 · {plan['breed_cn']} ({plan['breed']})",
        f"╠══════════════════════════════════════════════╣",
        f"║  年龄阶段: {plan['age_stage']} ({plan['age_months']} 月龄)",
        f"║  体型分类: {plan['size_cn']}（标准体重 {plan['weight_range']}）",
        f"║  当前体重: {plan['weight_kg']} kg",
        f"║  体型评估: [{plan['body_condition']['status']}] {plan['body_condition']['message']}",
        f"╠══════════════════════════════════════════════╣",
        f"║  品种风险: {', '.join(plan['health_check']['breed_risks']) if plan['health_check']['breed_risks'] else '无特殊记录'}",
        f"╠══════════════════════════════════════════════╣",
        f"║  疫苗计划:",
    ]
    for v in plan["vaccine_advice"]:
        lines.append(f"║    · {v}")

    lines.append(f"╠══════════════════════════════════════════════╣")
    lines.append(f"║  护理要点:")
    for c in plan["care_tips"]:
        lines.append(f"║    · {c}")

    lines.append(f"╠══════════════════════════════════════════════╣")
    lines.append(f"║  饮食方案: {plan['diet_advice']}")
    lines.append(f"╚══════════════════════════════════════════════╝")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════
#  HealthRiskMLP 集成（惰性加载）
# ═══════════════════════════════════════════════════════════

_mlp_predictor = None


def _get_mlp_health_risks(breed_en: str,
                          age_months: float,
                          weight_kg: float) -> dict:
    global _mlp_predictor

    if _mlp_predictor is None:
        try:
            from models.health_risk_mlp import HealthRiskPredictor
            class_map = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "models", "class_map.json")
            _mlp_predictor = HealthRiskPredictor(
                num_breeds=136,
                class_map_path=class_map if os.path.exists(class_map) else None,
            )
        except Exception:
            _mlp_predictor = False

    if _mlp_predictor is False or _mlp_predictor is None:
        return {"enabled": False}

    try:
        result = _mlp_predictor.predict(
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
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    test_cases = [
        ("Chihuahua", 24, 2.0),           # 超小型犬，青年
        ("Border Terrier", 18, 6.5),       # 小型犬，青年
        ("Golden Retriever", 48, 32.0),    # 大型犬，成年
        ("German Shepherd Dog", 96, 45.0), # 大型犬，老年，偏胖
        ("Wolfhound", 120, 52.0),          # 巨型犬，老年
    ]

    for breed, age, weight in test_cases:
        plan = generate_care_plan(breed, age_months=age, weight_kg=weight)
        print(format_care_plan(plan))
        print()
