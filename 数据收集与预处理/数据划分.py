import os
import shutil
import random

BASE_PATH = r"C:\Users\86135\Desktop\宠物博士程序设计"
IMG_SRC = os.path.join(BASE_PATH, "preprocessed_dog_img")
JSON_SRC = os.path.join(BASE_PATH, "preprocessed_json")

SPLIT_ROOT = os.path.join(BASE_PATH, "split_dataset")
train_img = os.path.join(SPLIT_ROOT, "train", "images")
train_json = os.path.join(SPLIT_ROOT, "train", "labels")
val_img = os.path.join(SPLIT_ROOT, "val", "images")
val_json = os.path.join(SPLIT_ROOT, "val", "labels")
test_img = os.path.join(SPLIT_ROOT, "test", "images")
test_json = os.path.join(SPLIT_ROOT, "test", "labels")

for p in [train_img, train_json, val_img, val_json, test_img, test_json]:
    os.makedirs(p, exist_ok=True)

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

def split_dataset():
    img_suffix_list = (".jpg", ".jpeg", ".png", ".bmp")
    base_name_list = []

    print("正在检查源文件夹...")
    if not os.path.isdir(IMG_SRC):
        print(f"错误：图片文件夹不存在 {IMG_SRC}")
        return
    if not os.path.isdir(JSON_SRC):
        print(f"错误：标注文件夹不存在 {JSON_SRC}")
        return
    print("文件夹校验通过，开始匹配成对样本...")

    img_names = os.listdir(IMG_SRC)
    total_scan = len(img_names)
    print(f"扫描图片总数量：{total_scan}")

    for idx, filename in enumerate(img_names):
        name_no_ext, ext = os.path.splitext(filename)
        if ext.lower() in img_suffix_list:
            json_path = os.path.join(JSON_SRC, f"{name_no_ext}.json")
            if os.path.exists(json_path):
                base_name_list.append(name_no_ext)

        if (idx + 1) % 500 == 0:
            print(f"已扫描 {idx+1}/{total_scan}，当前匹配成功样本：{len(base_name_list)}")

    total_match = len(base_name_list)
    print(f"\n匹配完成，有效成对样本总数：{total_match}")
    if total_match == 0:
        print("没有找到任何图片+JSON成对样本，终止划分！")
        return


    random.shuffle(base_name_list)
    train_end = int(total_match * TRAIN_RATIO)
    val_end = train_end + int(total_match * VAL_RATIO)
    train_set = base_name_list[:train_end]
    val_set = base_name_list[train_end:val_end]
    test_set = base_name_list[val_end:]
    print(f"划分完成：训练{len(train_set)} 验证{len(val_set)} 测试{len(test_set)}")

    def copy_sample(base_name, dst_img, dst_json):
        for ext in img_suffix_list:
            img_path = os.path.join(IMG_SRC, base_name + ext)
            if os.path.exists(img_path):
                shutil.copy2(img_path, os.path.join(dst_img, base_name + ext))
                break
        shutil.copy2(os.path.join(JSON_SRC, base_name + ".json"),
                      os.path.join(dst_json, base_name + ".json"))

    print("开始复制训练集...")
    for n in train_set:
        copy_sample(n, train_img, train_json)
    print("开始复制验证集...")
    for n in val_set:
        copy_sample(n, val_img, val_json)
    print("开始复制测试集...")
    for n in test_set:
        copy_sample(n, test_img, test_json)

    print("\n========== 数据集划分结束（8:1:1） ==========")
    print(f"总有效样本：{total_match}")
    print(f"训练集数量：{len(train_set)}")
    print(f"验证集数量：{len(val_set)}")
    print(f"测试集数量：{len(test_set)}")
    print(f"输出目录：{SPLIT_ROOT}")

if __name__ == "__main__":
    split_dataset()