import os
import json
import random
import matplotlib.pyplot as plt
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageEnhance


BASE_PATH = r"C:\Users\86135\Desktop\宠物博士程序设计"
JSON_DIR = os.path.join(BASE_PATH, "preprocessed_json")
IMG_DIR = os.path.join(BASE_PATH, "preprocessed_dog_img")
REPORT_IMG = os.path.join(BASE_PATH, "报告图片")
os.makedirs(REPORT_IMG, exist_ok=True)


plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def get_all_breed_stat():
    """统计所有犬种样本数量"""
    breed_list = []
    json_files = [f for f in os.listdir(JSON_DIR) if f.endswith(".json")]
    for fname in json_files:
        j_path = os.path.join(JSON_DIR, fname)
        try:
            with open(j_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                breed = data["breeds"][0].strip()
                breed_list.append(breed)
        except Exception:
            continue
    cnt = Counter(breed_list)
    sorted_breed = sorted(cnt.items(), key=lambda x: x[1], reverse=True)
    return sorted_breed

def draw_breed_distribution(top_n=25):
    """绘制样本类别分布柱状图（默认前25名）"""
    breed_data = get_all_breed_stat()
    top_data = breed_data[:top_n]
    names = [x[0] for x in top_data]
    nums = [x[1] for x in top_data]

    plt.figure(figsize=(14, 7), dpi=120)
    plt.bar(range(len(names)), nums, color="#4472C4")
    plt.xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    plt.xlabel("犬种名称")
    plt.ylabel("样本数量")
    plt.title(f"犬种样本数量分布（样本最多前{top_n}个品种）")
    plt.tight_layout()
    save_path = os.path.join(REPORT_IMG, "犬种分布柱状图.png")
    plt.savefig(save_path)
    plt.show()
    print(f"分布柱状图已保存：{save_path}")
    return breed_data

def sample_visualization():
    """随机抽取若干样本可视化展示（Pillow读取，规避长路径OpenCV报错）"""
    img_suffix = (".jpg", ".jpeg", ".png")
    all_img = []
    for f in os.listdir(IMG_DIR):
        if f.lower().endswith(img_suffix):
            all_img.append(f)
    random.shuffle(all_img)

    valid_imgs = []
    for fname in all_img:
        p = os.path.join(IMG_DIR, fname)
        try:
            test_pil = Image.open(p).convert("RGB")
            valid_imgs.append(fname)
        except Exception:
            continue
        if len(valid_imgs) >= 9:
            break

    if len(valid_imgs) == 0:
        print(" 没有可正常读取的图片，跳过样本可视化")
        return

    fig, axes = plt.subplots(3, 3, figsize=(12, 10), dpi=110)
    axes = axes.flatten()
    for i, fname in enumerate(valid_imgs):
        name_no_ext = os.path.splitext(fname)[0]
        img_path = os.path.join(IMG_DIR, fname)
        pil_img = Image.open(img_path).convert("RGB")
        img = np.array(pil_img)
        # 读取对应犬种名
        j_name = name_no_ext + ".json"
        j_path = os.path.join(JSON_DIR, j_name)
        breed = "未知"
        if os.path.exists(j_path):
            with open(j_path, "r", encoding="utf-8") as f:
                d = json.load(f)
                breed = d["breeds"][0]
        axes[i].imshow(img)
        axes[i].set_title(breed, fontsize=9)
        axes[i].axis("off")
    plt.tight_layout()
    save_path = os.path.join(REPORT_IMG, "样本可视化图.png")
    plt.savefig(save_path)
    plt.show()
    print(f"样本可视化图已保存：{save_path}")

if __name__ == "__main__":
    print("===== 开始统计犬种数量 =====")
    breed_total = get_all_breed_stat()
    print(f"数据集总犬种类别：{len(breed_total)}")
    print("样本量排名前10犬种：")
    for idx, (name, num) in enumerate(breed_total[:10], 1):
        print(f"{idx:2d}. {name:<25} {num} 张")

    print("\n===== 绘制犬种分布柱状图 =====")
    draw_breed_distribution(top_n=25)

    print("\n===== 随机样本可视化 =====")
    sample_visualization()

    print("\n全部数据分析与可视化完成，图片存放于【报告图片】文件夹")


def show_bar_chart():
    img_buffer = draw_breed_distribution(25)
    img = Image.open(img_buffer)

    chart_win = tk.Toplevel(root)
    chart_win.title("数据集样本数量柱状图")
    chart_win.geometry("1400x700")

    tk_img = ImageTk.PhotoImage(img)
    label = ttk.Label(chart_win, image=tk_img)
    label.image = tk_img
    label.pack(fill="both", expand=True)