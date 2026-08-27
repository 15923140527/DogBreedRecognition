# =============================================================
# info_recommend.py  —  犬博士 · 品种信息推荐
# =============================================================
"""
根据识别出的品种，推荐该品种的详细知识信息。
数据存储于同目录下的 breeds_data.json。

用法：
    from info_recommend import get_breed_info

    info = get_breed_info("Border Terrier")
    print(info["name_cn"])         # 边境梗
    print(info["size"])            # 小型犬
    print(info["temperament"])     # 性格特征
"""

import json
import os
from typing import Optional, Dict

# ═══════════════════════════════════════════════════════════
#  数据加载（惰性加载，首次调用时读取 JSON）
# ═══════════════════════════════════════════════════════════

_BREED_INFO: Optional[Dict] = None
_JSON_PATH = os.path.join(os.path.dirname(__file__), "breeds_data.json")


def _load_breed_info() -> Dict:
    """惰性加载品种数据（模块级单例）。"""
    global _BREED_INFO
    if _BREED_INFO is None:
        with open(_JSON_PATH, "r", encoding="utf-8") as f:
            _BREED_INFO = json.load(f)
    return _BREED_INFO


# ═══════════════════════════════════════════════════════════
#  API（对外接口与之前完全一致）
# ═══════════════════════════════════════════════════════════

def get_breed_info(breed_en: str) -> Optional[Dict]:
    """根据英文品种名获取详细信息。

    Args:
        breed_en: 英文品种名（如 "Border Terrier"）

    Returns:
        品种信息字典，未找到返回 None
    """
    data = _load_breed_info()

    # 精确匹配
    if breed_en in data:
        return dict(data[breed_en])

    # 模糊匹配（大小写不敏感）
    breed_lower = breed_en.lower().strip()
    for key in data:
        if key.lower() == breed_lower:
            return dict(data[key])

    # 部分匹配
    for key in data:
        if breed_lower in key.lower() or key.lower() in breed_lower:
            return dict(data[key])

    return None


def format_breed_card(info: Dict) -> str:
    """将品种信息格式化为可读文本卡片。

    Args:
        info: get_breed_info() 返回的字典

    Returns:
        格式化的多行文本
    """
    lines = [
        f"╔══════════════════════════════════════╗",
        f"║  {info['name_cn']} ({info['name_en']})",
        f"╠══════════════════════════════════════╣",
        f"║  原产地:    {info['origin']}",
        f"║  分组:      {info['group']}",
        f"║  体型:      {info['size']}",
        f"║  体重:      {info['weight']}",
        f"║  身高:      {info['height']}",
        f"║  寿命:      {info['lifespan']}",
        f"║  性格:      {info['temperament']}",
        f"║  被毛:      {info['coat']}",
        f"║  运动量:    {info['exercise']}",
        f"║  训练难度:  {info['trainability']}",
        f"║  健康风险:  {', '.join(info['health_risks'])}",
        f"╚══════════════════════════════════════╝",
    ]
    return "\n".join(lines)


def list_all_breeds() -> list:
    """列出知识库中所有品种的英文名。"""
    return list(_load_breed_info().keys())


def get_full_recommendation(breed_key: str) -> Optional[Dict]:
    """获取品种的完整推荐信息（供 GUI 使用）。

    返回结构适配 main.py 的 update_result 展示：
    - breed_info: 品种百科完整字段
    - personality: 性格描述（来自 temperament）
    - feeding: 饲养建议（来自 exercise + trainability）
    - diseases: 健康风险列表（供疾病提示 Tab）
    - risk_summary: 风险总结

    Args:
        breed_key: 品种英文名（如 "Border Terrier"）

    Returns:
        完整推荐字典，未找到返回 None
    """
    info = get_breed_info(breed_key)
    if info is None:
        return None

    # 疾病列表（供 disease_alert 风格展示）
    diseases = []
    for risk in info.get("health_risks", []):
        diseases.append({
            "name": risk,
            "risk": "中",  # 默认中风险
            "description": f"{info['name_cn']}的常见遗传/易感疾病",
            "prevention": "定期体检，关注相关症状",
        })

    return {
        "breed_info": info,
        "personality": info.get("temperament", "暂无信息"),
        "feeding": (
            f"运动需求: {info.get('exercise', '未知')}\n"
            f"训练难度: {info.get('trainability', '未知')}\n"
            f"被毛护理: {info.get('coat', '未知')}"
        ),
        "diseases": diseases,
        "risk_summary": (
            f"该品种需关注以下健康风险: {', '.join(info.get('health_risks', []))}。"
            f"建议每年体检一次，保持适量运动与均衡饮食。"
        ) if info.get("health_risks") else "暂无特殊风险记录，建议保持常规体检。",
    }


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    data = _load_breed_info()
    print(f"知识库品种数: {len(data)} (JSON 文件加载)")
    print()

    for breed in list(data.keys())[:3]:  # 只展示前 3 个，避免刷屏
        card = format_breed_card(data[breed])
        print(card)
        print()
    print("... (共 {} 个品种，省略其余)".format(len(data)))
