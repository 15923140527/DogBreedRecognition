# =============================================================
# config.py  —  模块2：宠物品种识别模型训练  全局配置
# （已更新：适配 127/178 品种大数据集，split_dataset 结构）
# =============================================================
import os

# -------- 路径配置 --------
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))

# ★ 新数据集根目录（split_dataset 已按 8:1:1 划分好）
DATASET_ROOT  = r"D:\桌面\大三综合设计\数据集.zip\数据集\数据集"
SPLIT_DIR     = os.path.join(DATASET_ROOT, "split_dataset")

TRAIN_DIR = os.path.join(SPLIT_DIR, "train")   # 含 images/ 和 labels/
VAL_DIR   = os.path.join(SPLIT_DIR, "val")
TEST_DIR  = os.path.join(SPLIT_DIR, "test")

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
OUTPUT_DIR     = os.path.join(BASE_DIR, "outputs")
FIGURE_DIR     = os.path.join(OUTPUT_DIR, "figures")
LOG_DIR        = os.path.join(BASE_DIR, "logs")

# ★ 类别映射文件（由 dataset.py 首次加载时自动生成并缓存）
CLASS_MAP_PATH = os.path.join(BASE_DIR, "class_map.json")

# -------- 类别配置（动态，由 dataset.py 统计得出）--------
# NUM_CLASSES 在运行时由 dataset.build_class_map() 赋值，
# 这里预设一个合理的初始值，运行时会被覆盖。
NUM_CLASSES = 178      # 实际类别数由数据集决定
CLASS_NAMES = []       # 运行时填充（list of breed str）

# -------- 图像预处理 --------
IMG_SIZE   = 224       # 统一输入尺寸
MEAN       = [0.485, 0.456, 0.406]   # ImageNet 均值
STD        = [0.229, 0.224, 0.225]   # ImageNet 标准差

# -------- 训练超参数（默认值） --------
BATCH_SIZE    = 32
NUM_EPOCHS    = 30
LR            = 1e-3       # 初始学习率
WEIGHT_DECAY  = 1e-4
NUM_WORKERS   = 0          # Windows 下建议 0
SEED          = 42

# -------- 模型选择 --------
# 可选: "resnet50" | "mobilenet"
MODELS_TO_TRAIN = ["resnet50", "mobilenet"]

# 迁移学习：是否冻结预训练骨干网络的参数（微调时改为 False）
FREEZE_BACKBONE = False

# -------- 早停配置 --------
EARLY_STOP_PATIENCE = 8    # 连续 N 个 epoch val_acc 无提升则停止

# -------- 日志 --------
PRINT_FREQ = 20          # 每隔多少 batch 打印一次（数据量大时适当调大）

# -------- 类别过滤（可选）--------
# 样本数少于此阈值的品种将被过滤，设为 0 表示不过滤
MIN_SAMPLES_PER_CLASS = 10
