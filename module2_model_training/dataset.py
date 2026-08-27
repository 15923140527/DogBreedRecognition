# =============================================================
# dataset.py  —  模块2：数据加载与增强
# （已更新：适配 split_dataset/train|val|test/images + labels 结构）
#
# 新数据集说明：
#   - split_dataset/{train,val,test}/images/  存放 PNG 图片（按 sample_XXXXXXXX.png 命名）
#   - split_dataset/{train,val,test}/labels/  存放同名 JSON（sample_XXXXXXXX.json）
#   - JSON 格式示例：
#       {"identity": "...", "breeds": ["Border Terrier"], "gender": "male",
#        "age_in_months": 36, "path": "images/xxxx.png"}
#   - 类别标签取 breeds[0]（品种名，如 "Golden Retriever"）
# =============================================================
import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import config


# ─────────────────────────────────────────────────────────────
#  步骤1：统计训练集所有品种并建立类别映射
#  结果会缓存到 config.CLASS_MAP_PATH（class_map.json），
#  避免每次运行都重新扫描 4 万个 JSON。
# ─────────────────────────────────────────────────────────────
def build_class_map(force_rebuild: bool = False) -> dict:
    """
    扫描训练集 labels 目录，统计各品种样本数，
    过滤样本过少的品种（< config.MIN_SAMPLES_PER_CLASS），
    返回并缓存 {breed_name: class_index} 字典。

    同时更新 config.CLASS_NAMES 和 config.NUM_CLASSES。
    """
    cache_path = config.CLASS_MAP_PATH

    # 如果缓存存在且不强制重建，直接加载
    if os.path.exists(cache_path) and not force_rebuild:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        class_to_idx = data["class_to_idx"]
        class_names  = data["class_names"]
        print(f"[dataset] 已从缓存加载类别映射：{len(class_names)} 个品种 → {cache_path}")
        # 同步到 config
        config.CLASS_NAMES  = class_names
        config.NUM_CLASSES  = len(class_names)
        return class_to_idx

    print("[dataset] 正在扫描训练集标签，建立类别映射（首次运行较慢）...")
    label_dir = os.path.join(config.TRAIN_DIR, "labels")
    from collections import Counter
    counter = Counter()

    for fname in os.listdir(label_dir):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(label_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                d = json.load(f)
            breeds = d.get("breeds", [])
            if breeds:
                counter[breeds[0]] += 1
        except Exception:
            pass

    # 过滤样本过少的品种
    min_n = config.MIN_SAMPLES_PER_CLASS
    if min_n > 0:
        filtered = {b: c for b, c in counter.items() if c >= min_n}
        removed = len(counter) - len(filtered)
        if removed > 0:
            print(f"  过滤掉 {removed} 个样本数 < {min_n} 的品种，"
                  f"剩余 {len(filtered)} 个品种")
    else:
        filtered = dict(counter)

    # 按品种名排序，保证每次映射一致
    class_names  = sorted(filtered.keys())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    # 打印品种分布前10和后10
    top10 = sorted(filtered.items(), key=lambda x: -x[1])[:10]
    bot10 = sorted(filtered.items(), key=lambda x:  x[1])[:10]
    print(f"  品种总数: {len(class_names)}")
    print(f"  样本最多的10个品种: {[(b, c) for b, c in top10]}")
    print(f"  样本最少的10个品种: {[(b, c) for b, c in bot10]}")

    # 缓存到文件
    os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else ".", exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump({"class_to_idx": class_to_idx,
                   "class_names":  class_names,
                   "counts":       dict(counter)},
                  f, ensure_ascii=False, indent=2)
    print(f"  类别映射已缓存 → {cache_path}")

    # 同步到 config
    config.CLASS_NAMES  = class_names
    config.NUM_CLASSES  = len(class_names)
    return class_to_idx


# ─────────────────────────────────────────────────────────────
#  步骤2：自定义 Dataset
# ─────────────────────────────────────────────────────────────
class DogBreedDataset(Dataset):
    """
    从 split_dataset/{train|val|test}/images 和 labels 读取数据。

    对于不在 class_to_idx 中的品种（过滤掉的稀有品种），
    该样本会被跳过，不进入数据集。
    """

    def __init__(self, split_dir: str, class_to_idx: dict,
                 transform=None, phase: str = "train"):
        """
        split_dir   : 例如 config.TRAIN_DIR（里面含 images/ 和 labels/ 两个子目录）
        class_to_idx: 品种名 → 整数索引的字典
        transform   : torchvision 变换
        phase       : 'train' | 'val' | 'test'（用于日志输出）
        """
        self.img_dir      = os.path.join(split_dir, "images")
        self.label_dir    = os.path.join(split_dir, "labels")
        self.class_to_idx = class_to_idx
        self.transform    = transform
        self.phase        = phase

        # 扫描并建立 (图片路径, 标签索引) 列表
        self.samples = []
        skipped = 0
        for fname in sorted(os.listdir(self.img_dir)):
            if not fname.lower().endswith(".png"):
                continue
            stem = os.path.splitext(fname)[0]          # "sample_00000001"
            json_path = os.path.join(self.label_dir, stem + ".json")
            if not os.path.exists(json_path):
                skipped += 1
                continue

            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                breeds = d.get("breeds", [])
                if not breeds:
                    skipped += 1
                    continue
                breed = breeds[0]
                if breed not in class_to_idx:
                    skipped += 1    # 被过滤的稀有品种
                    continue
                label = class_to_idx[breed]
                img_path = os.path.join(self.img_dir, fname)
                self.samples.append((img_path, label))
            except Exception:
                skipped += 1

        print(f"  [{phase:5s}] 有效样本: {len(self.samples):6d}  |  跳过: {skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")   # 统一为 RGB（防止灰度图/RGBA）
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────────────────────
#  步骤3：图像变换
# ─────────────────────────────────────────────────────────────
def get_transforms(phase: str) -> transforms.Compose:
    """
    返回不同阶段的图像变换。
    phase: 'train' | 'val' | 'test'

    注意：数据集图片已经过预处理和增强（水平翻转等），
    但训练阶段仍添加随机变换以进一步提升泛化能力。
    """
    if phase == "train":
        return transforms.Compose([
            # 大数据集已预处理，直接 resize 即可，再加轻度随机增强
            transforms.Resize(256),
            transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.05),
            transforms.RandomRotation(15),
            transforms.RandomGrayscale(p=0.03),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(config.MEAN, config.STD),
        ])


# ─────────────────────────────────────────────────────────────
#  步骤4：对外接口 get_dataloaders()
# ─────────────────────────────────────────────────────────────
def get_dataloaders():
    """
    建立并返回 train / val / test 三个 DataLoader，
    以及类别名列表 class_names（与索引顺序对应）。

    返回:
        dataloaders  : dict {"train": ..., "val": ..., "test": ...}
        class_names  : list[str]（长度 = NUM_CLASSES）
        dataset_sizes: dict {"train": n, "val": n, "test": n}
    """
    # 1. 建立类别映射（首次扫描并缓存）
    class_to_idx = build_class_map()
    class_names  = config.CLASS_NAMES   # 已由 build_class_map() 同步

    split_dirs = {
        "train": config.TRAIN_DIR,
        "val":   config.VAL_DIR,
        "test":  config.TEST_DIR,
    }

    print("\n[dataset] 加载数据集...")
    datasets_dict = {
        phase: DogBreedDataset(
            split_dir    = path,
            class_to_idx = class_to_idx,
            transform    = get_transforms(phase),
            phase        = phase,
        )
        for phase, path in split_dirs.items()
    }

    dataloaders = {
        "train": DataLoader(
            datasets_dict["train"],
            batch_size  = config.BATCH_SIZE,
            shuffle     = True,
            num_workers = config.NUM_WORKERS,
            pin_memory  = True,
            drop_last   = True,
        ),
        "val": DataLoader(
            datasets_dict["val"],
            batch_size  = config.BATCH_SIZE,
            shuffle     = False,
            num_workers = config.NUM_WORKERS,
            pin_memory  = True,
        ),
        "test": DataLoader(
            datasets_dict["test"],
            batch_size  = config.BATCH_SIZE,
            shuffle     = False,
            num_workers = config.NUM_WORKERS,
            pin_memory  = True,
        ),
    }

    dataset_sizes = {k: len(v) for k, v in datasets_dict.items()}

    print("\n" + "=" * 55)
    print("数据集加载完成：")
    for k, v in dataset_sizes.items():
        print(f"  {k:6s}: {v:6d} 张图片")
    print(f"  品种总数: {len(class_names)}")
    print(f"  前5类: {class_names[:5]}")
    print("=" * 55)

    return dataloaders, class_names, dataset_sizes


# ─────────────────────────────────────────────────────────────
#  调试：直接运行可查看数据集信息
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loaders, names, sizes = get_dataloaders()
    print(f"\nNUM_CLASSES = {config.NUM_CLASSES}")
    print(f"CLASS_NAMES[:10] = {config.CLASS_NAMES[:10]}")
    # 取一个 batch 看 shape
    imgs, labels = next(iter(loaders["train"]))
    print(f"一个 batch 形状: images={imgs.shape}, labels={labels.shape}")
    print(f"labels 范围: min={labels.min()}, max={labels.max()}")
