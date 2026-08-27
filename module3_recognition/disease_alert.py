# =============================================================
# disease_alert.py  —  犬博士 · 疾病提示模块
# =============================================================
"""
根据品种识别结果，输出该品种的易感疾病详细信息 + 通用常见犬病警告。
模块四可直接 import 使用，无需依赖其他模块三文件。

用法：
    from disease_alert import get_disease_alert, format_disease_card

    alert = get_disease_alert("Border Terrier")
    # 返回 {"breed_diseases": [...], "common_diseases": [...]}

    card = format_disease_card(alert)
    # 返回格式化的终端可读文本
"""

from typing import Optional, Dict, List


# ═══════════════════════════════════════════════════════════
#  品种易感疾病库（详细版）
# ═══════════════════════════════════════════════════════════

BREED_DISEASES = {
    "Border Terrier": [
        {
            "name": "髌骨脱位",
            "level": "中危",
            "symptom": "后腿跛行、跳跃式步态、膝关节弹响",
            "cause": "遗传性骨骼结构异常，小型犬高发",
            "prevention": "控制体重、避免过度跳跃、补充关节营养（葡萄糖胺）",
            "treatment": "轻度可保守治疗，重度需手术复位",
            "age_risk": "1-3岁首次出现",
        },
        {
            "name": "进行性视网膜萎缩（PRA）",
            "level": "高危",
            "symptom": "夜盲、瞳孔散大、逐渐失明",
            "cause": "常染色体隐性遗传，视网膜感光细胞退化",
            "prevention": "无法预防，但可通过基因检测筛查携带者",
            "treatment": "目前无有效治疗方法，需适应低视力环境",
            "age_risk": "3-5岁开始显现",
        },
        {
            "name": "过敏性皮炎",
            "level": "低危",
            "symptom": "皮肤瘙痒、红斑、脱毛、反复舔舐爪部",
            "cause": "食物或环境过敏原（花粉、尘螨、谷物）",
            "prevention": "使用低敏犬粮、定期驱虫、保持环境清洁",
            "treatment": "抗组胺药、皮质类固醇、脱敏治疗",
            "age_risk": "任何年龄",
        },
    ],
    "German Shepherd Dog": [
        {
            "name": "髋关节发育不良",
            "level": "高危",
            "symptom": "后肢无力、起身困难、兔子跳步态、运动不耐受",
            "cause": "遗传+环境因素，髋臼与股骨头吻合不良",
            "prevention": "选择有OFA/PennHIP认证的繁育者、控制幼犬期体重",
            "treatment": "轻中度用NSAIDs+物理治疗，重度需全髋置换",
            "age_risk": "6-18个月开始显现",
        },
        {
            "name": "肘关节发育不良",
            "level": "高危",
            "symptom": "前肢跛行、肘部肿胀、活动减少",
            "cause": "遗传性肘关节骨碎片/软骨发育异常",
            "prevention": "控制生长速度、避免高冲击运动",
            "treatment": "关节镜清理、矫正手术",
            "age_risk": "4-12个月",
        },
        {
            "name": "退行性脊髓病（DM）",
            "level": "高危",
            "symptom": "后肢共济失调、拖行后爪、肌肉萎缩、最终瘫痪",
            "cause": "SOD1基因突变，脊髓神经纤维退化",
            "prevention": "基因检测筛查，但无法完全预防",
            "treatment": "无治愈方法，物理治疗和辅助器具可延缓进展",
            "age_risk": "8岁以上高发",
        },
        {
            "name": "胃扭转（GDV）",
            "level": "极高危",
            "symptom": "腹部急剧膨胀、干呕、烦躁不安、休克",
            "cause": "进食过快、饭后剧烈运动，胸深型犬高发",
            "prevention": "少食多餐、慢食碗、饭后1小时内不运动",
            "treatment": "需立即就医！紧急手术复位+胃固定术，死亡率高",
            "age_risk": "成年后任何年龄，中老年多发",
        },
    ],
    "Whippet": [
        {
            "name": "心律失常（扩张型心肌病）",
            "level": "中危",
            "symptom": "运动耐力下降、咳嗽、昏厥、心律不齐",
            "cause": "遗传性心肌病变，心脏扩大泵血功能下降",
            "prevention": "定期心脏超声筛查，避免过度剧烈运动",
            "treatment": "利尿剂、ACE抑制剂、匹莫苯丹等药物控制",
            "age_risk": "5-8岁高发",
        },
        {
            "name": "皮肤敏感/薄皮症",
            "level": "低危",
            "symptom": "皮肤易擦伤、对麻醉药敏感、怕冷",
            "cause": "惠比特犬体脂率极低、皮肤薄嫩",
            "prevention": "注意保暖、使用软垫卧具、减少激烈碰撞",
            "treatment": "对症处理伤口，麻醉时需告知兽医品种特性",
            "age_risk": "全年龄段",
        },
        {
            "name": "进行性视网膜萎缩（PRA）",
            "level": "中危",
            "symptom": "夜盲→日间视力下降→失明",
            "cause": "遗传性视网膜退化",
            "prevention": "基因检测筛查种犬",
            "treatment": "无治愈方法，抗氧化剂可延缓",
            "age_risk": "4-7岁显现",
        },
    ],
    "Australian Cattle Dog": [
        {
            "name": "进行性视网膜萎缩（PRA）",
            "level": "高危",
            "symptom": "夜盲、瞳孔散大、逐渐丧失视力",
            "cause": "prcd-PRA基因突变，澳洲牧牛犬为高发品种",
            "prevention": "DNA基因检测筛查，淘汰携带者种犬",
            "treatment": "目前无有效治疗，需环境适应训练",
            "age_risk": "3-6岁开始显现",
        },
        {
            "name": "髋关节发育不良",
            "level": "中危",
            "symptom": "后肢僵硬、运动不耐受、起身困难",
            "cause": "多基因遗传+环境因素",
            "prevention": "OFA筛查种犬、控制幼犬生长速度",
            "treatment": "体重管理+抗炎药+物理治疗，严重时手术",
            "age_risk": "6-18个月",
        },
        {
            "name": "先天性耳聋",
            "level": "中危",
            "symptom": "对声音无反应、睡眠中不易惊醒",
            "cause": "与白色被毛基因相关，内耳血管退化",
            "prevention": "BAER听力测试筛查幼犬",
            "treatment": "无法治愈，可通过手语训练适应",
            "age_risk": "出生即存在，6-8周可检测",
        },
    ],
}


# ═══════════════════════════════════════════════════════════
#  通用常见犬病库（不分品种）
# ═══════════════════════════════════════════════════════════

COMMON_DISEASES = [
    {
        "name": "犬瘟热",
        "level": "极高危",
        "symptom": "双相热（反复发烧）、脓性眼鼻分泌物、咳嗽、呕吐腹泻、神经症状（抽搐）",
        "cause": "犬瘟热病毒（CDV），空气传播，高度传染",
        "prevention": "按时接种核心疫苗（幼犬6-8周首免）",
        "treatment": "无特效抗病毒药，以支持治疗为主，死亡率可达50-80%",
        "age_risk": "未接种疫苗的幼犬最高危",
    },
    {
        "name": "犬细小病毒肠炎",
        "level": "极高危",
        "symptom": "剧烈呕吐、血便（番茄酱样）、精神萎靡、脱水",
        "cause": "犬细小病毒（CPV-2），粪-口传播，环境存活长达数月",
        "prevention": "按时接种核心疫苗，幼犬期避免接触陌生犬只粪便",
        "treatment": "需住院输液+抗呕吐+抗生素防继发感染，及时治疗存活率可达90%",
        "age_risk": "6周-6月龄幼犬最高危",
    },
    {
        "name": "犬窝咳（传染性气管支气管炎）",
        "level": "中危",
        "symptom": "干咳（似鹅叫/卡异物声）、流鼻涕、轻度发热",
        "cause": "多种病原体（副流感病毒+支气管败血波氏杆菌等）混合感染",
        "prevention": "接种窝咳疫苗（Bordetella），避免密集犬舍环境",
        "treatment": "多为自限性疾病，7-14天自愈；重症用抗生素+止咳药",
        "age_risk": "任何年龄，幼犬/老犬症状更重",
    },
    {
        "name": "犬心丝虫病",
        "level": "高危",
        "symptom": "干咳、运动不耐受、体重下降、腹水（晚期）",
        "cause": "蚊子叮咬传播心丝虫幼虫，成虫寄生于心脏和肺动脉",
        "prevention": "每月一次心丝虫预防药（伊维菌素/米尔贝肟）",
        "treatment": "成虫杀灭治疗过程痛苦且有风险，预防远优于治疗",
        "age_risk": "成年犬，蚊虫季节多发",
    },
    {
        "name": "牙周病",
        "level": "中危",
        "symptom": "口臭、牙龈红肿出血、牙齿松动、进食困难",
        "cause": "牙菌斑→牙结石→细菌感染→牙周组织破坏",
        "prevention": "每周2-3次刷牙、使用洁齿骨、定期洗牙",
        "treatment": "专业洁牙（需麻醉）+ 拔除松动牙 + 抗生素",
        "age_risk": "3岁以上发病率>80%",
    },
    {
        "name": "外耳炎",
        "level": "低危",
        "symptom": "摇头、抓耳、耳道红肿、异味分泌物",
        "cause": "细菌/酵母菌感染，垂耳犬种、过敏体质犬高发",
        "prevention": "每周检查耳道、定期使用洗耳液清洁",
        "treatment": "耳道清洗+抗生素/抗真菌滴耳液",
        "age_risk": "任何年龄",
    },
    {
        "name": "肥胖症",
        "level": "中危",
        "symptom": "体重超标（>标准体重15%）、活动减少、呼吸困难",
        "cause": "过度喂食+运动不足，绝育后代谢降低",
        "prevention": "控制每日热量摄入、定时定量、保证每日运动",
        "treatment": "减重犬粮+增加运动+定期称重监测",
        "age_risk": "中年犬（3-8岁）最常见",
    },
]


# ═══════════════════════════════════════════════════════════
#  API
# ═══════════════════════════════════════════════════════════

def get_disease_alert(breed_en: str) -> Dict:
    """根据品种获取疾病提示信息。

    模块四调用示例：
        alert = get_disease_alert("German Shepherd Dog")
        # 访问 alert["breed_diseases"] → 品种易感疾病列表
        # 访问 alert["common_diseases"]  → 通用常见犬病列表

    Args:
        breed_en: 英文品种名

    Returns:
        {
            "breed": str,                    # 品种名
            "breed_diseases": [dict, ...],   # 该品种的易感疾病（含症状/预防/治疗）
            "common_diseases": [dict, ...],   # 所有犬种通用常见疾病
            "total_breed_diseases": int,     # 品种疾病数
            "total_common_diseases": int,    # 通用疾病数
            "emergency_count": int,          # 极高危疾病数量
        }
    """
    # 精确匹配 → 模糊匹配
    breed_diseases = []
    if breed_en in BREED_DISEASES:
        breed_diseases = BREED_DISEASES[breed_en]
    else:
        breed_lower = breed_en.lower().strip()
        for key in BREED_DISEASES:
            if key.lower() == breed_lower:
                breed_diseases = BREED_DISEASES[key]
                break
        if not breed_diseases:
            for key in BREED_DISEASES:
                if breed_lower in key.lower() or key.lower() in breed_lower:
                    breed_diseases = BREED_DISEASES[key]
                    break

    # 统计极高危数量
    all_diseases = breed_diseases + COMMON_DISEASES
    emergency_count = sum(
        1 for d in all_diseases if d["level"] in ("极高危", "高危")
    )

    return {
        "breed": breed_en,
        "breed_diseases": breed_diseases,
        "common_diseases": COMMON_DISEASES,
        "total_breed_diseases": len(breed_diseases),
        "total_common_diseases": len(COMMON_DISEASES),
        "emergency_count": emergency_count,
    }


def format_disease_card(alert: Dict) -> str:
    """将疾病提示信息格式化为终端可读文本。

    Args:
        alert: get_disease_alert() 的返回值

    Returns:
        格式化的多行字符串
    """
    breed = alert["breed"]
    breed_diseases = alert["breed_diseases"]
    common_diseases = alert["common_diseases"]

    lines = []
    lines.append("╔" + "═" * 58 + "╗")
    lines.append(f"║  疾病健康提示 — {breed}")
    lines.append("╠" + "═" * 58 + "╣")

    # ── 品种易感疾病 ──
    if breed_diseases:
        lines.append("║  【品种易感疾病】")
        lines.append("║")
        for i, d in enumerate(breed_diseases, 1):
            level_icon = {"极高危": "🔴", "高危": "🟠", "中危": "🟡", "低危": "🟢"}
            icon = level_icon.get(d["level"], "⚪")
            lines.append(f"║  {i}. {icon} {d['name']}  [{d['level']}]")
            lines.append(f"║     症状: {d['symptom']}")
            lines.append(f"║     病因: {d['cause']}")
            lines.append(f"║     预防: {d['prevention']}")
            lines.append(f"║     处理: {d['treatment']}")
            lines.append(f"║     高发期: {d['age_risk']}")
            if i < len(breed_diseases):
                lines.append("║")
    else:
        lines.append("║  (暂无该品种的详细易感疾病数据)")
        lines.append("║")

    # ── 通用常见犬病 ──
    lines.append("╠" + "═" * 58 + "╣")
    lines.append("║  【通用常见犬病（所有犬种）】")
    lines.append("║")
    for i, d in enumerate(common_diseases, 1):
        level_icon = {"极高危": "🔴", "高危": "🟠", "中危": "🟡", "低危": "🟢"}
        icon = level_icon.get(d["level"], "⚪")
        lines.append(f"║  {i}. {icon} {d['name']}  [{d['level']}]")
        lines.append(f"║     症状: {d['symptom']}")
        lines.append(f"║     预防: {d['prevention']}")
        if i < len(common_diseases):
            lines.append("║")

    # ── 汇总统计 ──
    lines.append("╠" + "═" * 58 + "╣")
    lines.append(f"║  品种易感病: {alert['total_breed_diseases']} 种")
    lines.append(f"║  通用常见病: {alert['total_common_diseases']} 种")
    lines.append(f"║  高危及极高危: {alert['emergency_count']} 项")
    lines.append("╚" + "═" * 58 + "╝")

    return "\n".join(lines)


def get_disease_summary(breed_en: str) -> str:
    """简短摘要版本，适合嵌入到其他模块的输出中。

    Args:
        breed_en: 英文品种名

    Returns:
        简短摘要文本
    """
    alert = get_disease_alert(breed_en)
    breed_diseases = alert["breed_diseases"]
    common_diseases = alert["common_diseases"]

    parts = []

    if breed_diseases:
        parts.append(f"【{breed_en} 易感疾病】")
        for d in breed_diseases:
            parts.append(f"  • {d['name']} [{d['level']}] — {d['symptom'][:30]}...")
    else:
        parts.append(f"【{breed_en}】暂无品种特异疾病数据，请参考通用犬病")

    parts.append(f"\n【所有犬种需警惕】")
    high_risk = [d for d in common_diseases if d["level"] in ("极高危", "高危")]
    for d in high_risk[:3]:
        parts.append(f"  • {d['name']} [{d['level']}] — {d['prevention'][:40]}...")

    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    for breed in BREED_DISEASES:
        print(f"\n{'='*60}")
        print(f"  品种: {breed}")
        print(f"{'='*60}")

        alert = get_disease_alert(breed)
        print(format_disease_card(alert))

        print(f"\n  [简短摘要]")
        print(get_disease_summary(breed))
