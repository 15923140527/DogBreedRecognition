# =============================================================
# image_input.py  —  犬博士 · 图像输入与预处理
# =============================================================
"""
负责狗狗图片的读取、预处理，以及多场景模拟（遮挡/低光照/复杂背景）。

用法：
    from image_input import load_image, SCENARIOS

    img = load_image("dog.jpg")                 # 读取并预处理
    occluded = SCENARIOS["遮挡"](img)            # 应用遮挡
    low_light = SCENARIOS["低光照"](img)          # 应用低光照
    clutter   = SCENARIOS["复杂背景"](img)        # 应用复杂背景
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ── 图表标签 ──
LABELS = {
    "正常":   "Normal",
    "遮挡":   "Occlusion",
    "低光照": "Low Light",
    "复杂背景": "Clutter BG",
}
LABELS_CN = {
    "正常":   "正常",
    "遮挡":   "遮挡",
    "低光照": "低光照",
    "复杂背景": "复杂背景",
}


# ═══════════════════════════════════════════════════════════
#  图像加载
# ═══════════════════════════════════════════════════════════

def load_image(image_path: str, target_size: tuple = (224, 224)) -> Image.Image:
    """读取图片并缩放到目标尺寸。

    Args:
        image_path: 图片文件路径
        target_size: 目标尺寸 (宽, 高)，默认 224×224

    Returns:
        PIL.Image RGB 图片

    Raises:
        FileNotFoundError: 图片路径不存在
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.LANCZOS)
    return img


# ═══════════════════════════════════════════════════════════
#  场景模拟
# ═══════════════════════════════════════════════════════════

def apply_occlusion(img: Image.Image, ratio: float = 0.35) -> Image.Image:
    """中心矩形遮挡，模拟狗狗主体被部分遮挡的场景。

    遮挡区域位于图片中央（狗狗通常居中），覆盖面积约 35%。

    Args:
        img:   输入 PIL 图片
        ratio: 遮挡面积占比（默认 0.35 = 35%）

    Returns:
        带中心黑色矩形遮挡的图片
    """
    img = img.copy()
    w, h = img.size
    draw = ImageDraw.Draw(img)

    # 中心遮挡：在图片中央放置一个大矩形
    bw = int(w * np.sqrt(ratio))
    bh = int(h * np.sqrt(ratio))
    bx = (w - bw) // 2
    by = (h - bh) // 2
    draw.rectangle([bx, by, bx + bw, by + bh], fill=(0, 0, 0))

    return img


def apply_low_light(img: Image.Image, factor: float = 0.20) -> Image.Image:
    """降低亮度并添加高斯噪声，模拟低光照环境。

    Args:
        img:    输入 PIL 图片
        factor: 亮度缩放因子（默认 0.20 = 20%）

    Returns:
        变暗 + 带噪声的图片
    """
    img = img.copy()
    arr = np.array(img, dtype=np.float32) * factor
    noise = np.random.normal(0, 25, arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def apply_complex_bg(img: Image.Image) -> Image.Image:
    """在图片外围叠加随机纹理，模拟复杂背景场景。

    原图缩小至 70% 置于中央，周围填充模糊的随机纹理。

    Args:
        img: 输入 PIL 图片

    Returns:
        带复杂背景的图片
    """
    w, h = img.size

    # 生成随机纹理背景
    bg_arr = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    bg = Image.fromarray(bg_arr).filter(ImageFilter.GaussianBlur(radius=30))

    # 中间挖空放原图
    inner_w, inner_h = int(w * 0.7), int(h * 0.7)
    inner = img.resize((inner_w, inner_h), Image.LANCZOS)

    offset_x = (w - inner_w) // 2
    offset_y = (h - inner_h) // 2
    result = bg.copy()
    result.paste(inner, (offset_x, offset_y))
    return result


# ═══════════════════════════════════════════════════════════
#  场景字典（名称 → 变换函数）
# ═══════════════════════════════════════════════════════════

SCENARIOS = {
    "正常":       lambda img: img.copy(),
    "遮挡":       lambda img: apply_occlusion(img),
    "低光照":     lambda img: apply_low_light(img),
    "复杂背景":   lambda img: apply_complex_bg(img),
}


# ═══════════════════════════════════════════════════════════
#  自测
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("用法: python image_input.py <图片路径>")
        print("  读取图片并生成 4 种场景变体到当前目录")
        sys.exit(1)

    path = sys.argv[1]
    img = load_image(path)
    print(f"原图加载成功: {img.size}")

    for name, fn in SCENARIOS.items():
        out = fn(img)
        fname = f"_scene_{LABELS[name]}.png"
        out.save(fname)
        print(f"  [{name}] → {fname}")
