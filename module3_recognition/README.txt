犬博士 · 模块3 使用说明（重构版 v2.0）
=========================================

## 文件结构

module3_recognition/
├── main_app.py           # 主程序（PyQt5 GUI，识别 + 知识库推荐 + 智能辅助）
├── predictor.py          # 底层预测器（MobileNetV3 / ResNet50 / EfficientNet-B0）
├── breed_recognition.py  # 品种识别封装（BreedRecognizer，对外 API 接口）
├── dog_info.py           # 宠物知识库（118 品种，含疾病/性格/饲养）
├── info_recommend.py     # 信息推荐模块（结构化推荐接口）
├── smart_assist.py       # 智能辅助模块（年龄/体型/健康判断）
├── train_model.py        # 模型训练脚本（支持命令行 / 被 GUI 调用）
├── analysis.py           # 识别效果分析（遮挡 / 低光照 / 复杂背景）
├── effect_analysis.py    # 效果分析可视化（对比图表生成）
├── image_input.py        # 图片输入处理（预处理/增强）
├── models/               # 存放训练好的 .pth 文件（训练后自动生成）
│   ├── mobilenetv3_best.pth
│   ├── resnet50_best.pth
│   ├── efficientnet_b0_best.pth
│   └── class_to_idx.json   # 训练时自动生成
├── split_dataset/        # 数据集（由模块1产出）
│   ├── train/
│   ├── val/
│   └── test/
└── analysis_results/     # 分析输出目录（自动生成）

============================================================
## 1. 依赖安装
============================================================

pip install torch torchvision PyQt5 opencv-python Pillow numpy matplotlib

GPU 加速（可选，推荐）：
  参考 https://pytorch.org/get-started/locally/ 安装对应 CUDA 版本的 PyTorch

============================================================
## 2. 运行主界面（GUI）
============================================================

python main_app.py

【界面功能说明】

左侧 - 图片输入区：
  - 模型选择下拉框：切换 MobileNetV3 / ResNet50 / EfficientNet-B0
  - 选择图片：加载本地 JPG/PNG/BMP 图片
  - 开始识别：对当前图像推理，输出品种 + 置信度
  - 效果分析：弹窗展示正常/遮挡/低光照/复杂背景 4 种场景对比

右侧 - 识别结果区（HTML 渲染）：
  - 品种名称（中英文）+ 置信度（含进度条可视化）
  - Top-3 候选品种表格
  - 品种特征表：原产地 / 体型 / 体重 / 寿命 / 性格
  - 饲养建议
  - 常见疾病：疾病名 + 风险等级 + 预防建议
  - 智能辅助：年龄阶段 / 体型分析 / 疫苗建议 / 健康状态 / 护理建议

============================================================
## 3. 命令行训练模型
============================================================

python train_model.py --model MobileNetV3 --epochs 30 --batch_size 32 --lr 0.001
python train_model.py --model ResNet50 --epochs 30 --batch_size 16 --lr 0.0005
python train_model.py --model EfficientNet-B0 --epochs 30 --batch_size 32 --lr 0.001
python train_model.py --model all --epochs 30

训练完成后输出：
  models/mobilenetv3_best.pth
  models/class_to_idx.json
  models/MobileNetV3_training_curve.png

============================================================
## 4. 识别效果分析
============================================================

python analysis.py
python analysis.py --model_dir models --test_dir split_dataset/test --max_per_class 30

输出：
  analysis_results/analysis_report.json
  analysis_results/model_comparison.png

============================================================
## 5. 模块对外 API（供模块4调用）
============================================================

详见 API_INTERFACE.md

核心接口：

  from breed_recognition import BreedRecognizer
  rec = BreedRecognizer(model_dir="models", model_name="ResNet50")
  rec.load()
  breed_cn, breed_en, confidence, top3 = rec.recognize(pil_image)

  from info_recommend import get_full_recommendation
  result = get_full_recommendation("husky")

  from smart_assist import generate_care_plan
  plan = generate_care_plan("husky", age_months=24)

============================================================
## 6. 数据集目录结构要求
============================================================

split_dataset/
├── train/
│   ├── husky/           <- 文件夹名 = 类别英文 key
│   │   └── *.jpg
│   ├── labrador/
│   └── ...
├── val/
└── test/

每个品种文件夹名称需与 dog_info.py 中的 key 一致。
