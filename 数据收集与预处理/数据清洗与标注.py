import os
import json
import shutil
from collections import Counter

BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_FOLDER = os.path.join(BASE_PATH, "json")
IMG_FOLDER = os.path.join(BASE_PATH, "dog_all_img")
CLEAN_JSON_DIR = os.path.join(BASE_PATH, "clean_json")
CLEAN_IMG_DIR = os.path.join(BASE_PATH, "clean_dog_img")

os.makedirs(CLEAN_JSON_DIR, exist_ok=True)
os.makedirs(CLEAN_IMG_DIR, exist_ok=True)

total_json_original = 0
total_img_original = 0
invalid_json_count = 0
missing_img_label_count = 0
dup_img_count = 0
label_error_count = 0
valid_sample_total = 0
breed_stat = Counter()


def preload_all_image_paths(img_root):
    img_suffix = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    img_name_to_path = {}
    for root, _, files in os.walk(img_root):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext in img_suffix:
                img_name_to_path[filename] = os.path.join(root, filename)
    return img_name_to_path, len(img_name_to_path)


def get_img_full_name_from_json(json_data):
    img_relative_path = json_data.get("path", "")
    if not img_relative_path:
        return None
    img_name = os.path.basename(img_relative_path)
    return img_name


def check_breed_label(json_data):
    breeds = json_data.get("breeds", [])
    if not isinstance(breeds, list) or len(breeds) == 0:
        return False, None
    breed_name = breeds[0].strip()
    if len(breed_name) == 0:
        return False, None
    return True, breed_name


def data_clean_main():
    global total_json_original, total_img_original, invalid_json_count
    global missing_img_label_count, dup_img_count, label_error_count, valid_sample_total

    img_map, total_img_original = preload_all_image_paths(IMG_FOLDER)

    json_file_list = [f for f in os.listdir(JSON_FOLDER) if f.lower().endswith(".json")]
    total_json_original = len(json_file_list)
    print(f"========== 原始数据集统计 ==========")
    print(f"原始标签JSON总数：{total_json_original}")
    print(f"原始图片总数：{total_img_original}\n")

    existed_img_names = set()
    total_len = len(json_file_list)
    for idx, json_name in enumerate(json_file_list):
        if idx % 5000 == 0:
            print(f"正在处理，已完成 {idx}/{total_len} 个JSON文件")

        json_path = os.path.join(JSON_FOLDER, json_name)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                json_content = json.load(f)
        except Exception:
            invalid_json_count += 1
            continue

        label_ok, breed = check_breed_label(json_content)
        if not label_ok:
            label_error_count += 1
            continue

        img_name = get_img_full_name_from_json(json_content)
        if img_name is None:
            missing_img_label_count += 1
            continue

        img_real_path = img_map.get(img_name)
        if img_real_path is None:
            missing_img_label_count += 1
            continue

        if img_name in existed_img_names:
            dup_img_count += 1
            continue
        existed_img_names.add(img_name)

        valid_sample_total += 1
        breed_stat[breed] += 1
        shutil.copy2(json_path, os.path.join(CLEAN_JSON_DIR, json_name))
        shutil.copy2(img_real_path, os.path.join(CLEAN_IMG_DIR, img_name))

    print("\n========== 数据清洗完成汇总 ==========")
    print(f"无效JSON文件（解析失败）：{invalid_json_count}")
    print(f"标签格式异常样本：{label_error_count}")
    print(f"图片缺失对应标签：{missing_img_label_count}")
    print(f"重复图片剔除数量：{dup_img_count}")
    print(f"清洗后有效样本总数：{valid_sample_total}")
    print(f"清洗后剩余图片：{len(existed_img_names)}")

    print("\n========== 清洗后各犬种样本分布 ==========")
    for breed, num in sorted(breed_stat.items()):
        print(f"{breed:<18} {num} 张")

if __name__ == "__main__":
    data_clean_main()