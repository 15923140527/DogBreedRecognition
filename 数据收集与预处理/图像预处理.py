import os
import cv2
import numpy as np
import random
from PIL import Image, ImageEnhance


BASE_PATH = r"C:\Users\86135\Desktop\宠物博士程序设计"
INPUT_IMG_DIR = os.path.join(BASE_PATH, "clean_dog_img")
INPUT_JSON_DIR = os.path.join(BASE_PATH, "clean_json")

OUTPUT_IMG_DIR = os.path.join(BASE_PATH, "preprocessed_dog_img")
OUTPUT_JSON_DIR = os.path.join(BASE_PATH, "preprocessed_json")

TARGET_SIZE = (224, 224)
AUG_NUM = 4  # 控制：1张原图生成 4 张增强样本，可自行修改为2/3/5

os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)

def random_rotate(image):
    angle = random.randint(-15, 15)
    h, w = image.shape[:2]
    rotate_mat = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img_rot = cv2.warpAffine(image, rotate_mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img_rot

def horizontal_flip(image):
    if random.random() > 0.5:
        image = cv2.flip(image, 1)
    return image

def adjust_brightness(image):
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    enhancer = ImageEnhance.Brightness(pil_img)
    factor = random.uniform(0.6, 1.4)
    pil_img = enhancer.enhance(factor)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

def gaussian_blur(image):
    if random.random() > 0.7:
        image = cv2.GaussianBlur(image, (3, 3), sigmaX=random.uniform(0.5, 1.2))
    return image

def random_crop(image):
    h, w = image.shape[:2]
    scale = random.uniform(0.85, 1.0)
    new_h, new_w = int(h * scale), int(w * scale)
    x_start = random.randint(0, w - new_w)
    y_start = random.randint(0, h - new_h)
    crop_img = image[y_start:y_start+new_h, x_start:x_start+new_w]
    return cv2.resize(crop_img, TARGET_SIZE)

def normalize_image(image):
    img_float = image.astype(np.float32) / 255.0
    return img_float

def generate_one_aug_sample(img_origin):
    """基于同一张原图，生成一组随机增强后的图片"""
    img = img_origin.copy()
    img = cv2.resize(img, (256, 256))
    img = random_rotate(img)
    img = horizontal_flip(img)
    img = adjust_brightness(img)
    img = gaussian_blur(img)
    img = random_crop(img)
    _ = normalize_image(img)
    return img

def batch_augment_with_json_match():
    img_map = {}
    img_suffix = (".jpg", ".jpeg", ".png", ".bmp")
    for filename in os.listdir(INPUT_IMG_DIR):
        name_no_ext, ext = os.path.splitext(filename)
        if ext.lower() in img_suffix:
            img_map[name_no_ext] = os.path.join(INPUT_IMG_DIR, filename)

    json_list = [f for f in os.listdir(INPUT_JSON_DIR) if f.lower().endswith(".json")]
    total_origin_pairs = len(json_list)
    total_generate = 0
    success_count = 0
    fail_count = 0
    seq_idx = 1

    print(f"原始配对样本总数：{total_origin_pairs}")
    print(f"单图扩增数量：每张原图生成 {AUG_NUM} 张增强样本\n")

    for idx, json_fname in enumerate(json_list, start=1):
        name_no_ext, _ = os.path.splitext(json_fname)
        json_in_path = os.path.join(INPUT_JSON_DIR, json_fname)

        # 匹配校验
        if name_no_ext not in img_map:
            fail_count += AUG_NUM
            print(f" {json_fname} 找不到匹配图片，跳过该组全部扩增")
            continue

        img_in_path = img_map[name_no_ext]
        # 读取原始底图
        try:
            pil_img = Image.open(img_in_path).convert("RGB")
            origin_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            fail_count += AUG_NUM
            print(f" 原图读取失败：{os.path.basename(img_in_path)}，跳过该组全部扩增")
            continue

        # 读取原JSON内容，所有增强副本共用同一份标注信息
        with open(json_in_path, "r", encoding="utf-8") as f_in:
            json_content = f_in.read()

        # 循环生成多张增强图 + 配套JSON
        for aug_sub in range(AUG_NUM):
            aug_img = generate_one_aug_sample(origin_img)
            base_new = f"sample_{seq_idx:08d}"
            img_ext = os.path.splitext(img_in_path)[1]
            img_out_name = base_new + img_ext
            json_out_name = base_new + ".json"

            img_out_path = os.path.join(OUTPUT_IMG_DIR, img_out_name)
            json_out_path = os.path.join(OUTPUT_JSON_DIR, json_out_name)

            # Pillow保存，解决保存失败问题
            try:
                rgb_img = cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB)
                pil_save = Image.fromarray(rgb_img)
                pil_save.save(img_out_path)
                write_ok = True
            except Exception as e:
                write_ok = False
                print(f"保存异常详情：{e}")

            if not write_ok:
                fail_count += 1
                print(f" 增强样本保存失败：{os.path.basename(img_in_path)} 变体{aug_sub+1}")
                seq_idx += 1
                continue


            with open(json_out_path, "w", encoding="utf-8") as f_out:
                f_out.write(json_content)

            success_count += 1
            total_generate += 1
            seq_idx += 1

        if idx % 500 == 0:
            print(f"进度：{idx}/{total_origin_pairs} | 累计成功生成：{success_count} | 失败：{fail_count}")

    print(f"\n========== 扩增预处理汇总 ==========")
    print(f"原始配对样本总数：{total_origin_pairs}")
    print(f"设定单图扩增数量：{AUG_NUM}")
    print(f"总共成功生成扩增样本：{success_count}")
    print(f"生成失败总数：{fail_count}")
    print(f"扩增后图片存放路径：{OUTPUT_IMG_DIR}")
    print(f"扩增配套JSON存放路径：{OUTPUT_JSON_DIR}")

if __name__ == "__main__":
    batch_augment_with_json_match()