import tkinter as tk
import tkinter.messagebox as messagebox
from tkinter import ttk, filedialog, scrolledtext
from PIL import Image, ImageTk
import cv2
import os
import sys
from io import BytesIO
import time
import tempfile
import json
current_path = os.path.abspath(__file__)
frontend_path = os.path.dirname(current_path)
integrate_dir = os.path.dirname(frontend_path)
project_root = os.path.dirname(integrate_dir)
if integrate_dir not in sys.path:
    sys.path.append(integrate_dir)
module3_path = os.path.join(project_root, "module3_recognition")
if module3_path not in sys.path:
    sys.path.append(module3_path)

breeds_all_data = {}
breed_json_path = os.path.join(project_root, "module3_recognition", "breeds_data.json")
try:
    with open(breed_json_path, "r", encoding="utf-8") as f:
        breeds_all_data = json.load(f)
except Exception as e:
    print("品种JSON文件加载失败：", e)

from backend.visual_api import (
    draw_breed_distribution,
    plot_training_curve,
    plot_confusion_heatmap,
    start_model_train
)


from breed_recognition import BreedRecognizer
from info_recommend import get_breed_info
from smart_assist import generate_care_plan

# ===================== 全局变量 =====================
img_display = None
photo_obj = None
current_img_path = None
batch_result_list = []
memory_cam_frame = None  # 摄像头内存帧专用变量

# 初始化识别器（后端加载方法 load()，匹配类定义）
recognizer = BreedRecognizer()
recognizer.load()

# ===================== 三个可视化图表弹窗函数（完全保留你原有逻辑） =====================
def show_bar_chart():
    img_buffer = draw_breed_distribution(top_n=25)
    img = Image.open(img_buffer)
    chart_win = tk.Toplevel(root)
    chart_win.title("数据集样本数量柱状图")
    win_w, win_h = 1200, 720
    chart_win.geometry(f"{win_w}x{win_h}")
    margin = 60
    max_w = win_w - margin
    max_h = win_h - margin
    img.thumbnail((max_w, max_h))

    tk_img = ImageTk.PhotoImage(img)
    label = ttk.Label(chart_win, image=tk_img)
    label.image = tk_img
    label.pack(expand=True)

def show_train_curve():
    try:
        img_buf = plot_training_curve(model_name="resnet50")
        img = Image.open(img_buf)
        win = tk.Toplevel(root)
        win.title("训练损失曲线&精度曲线")
        win.geometry("1280x760")

        w, h = img.size
        scale = 0.7
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

        tk_img = ImageTk.PhotoImage(img)
        lab = ttk.Label(win, image=tk_img)
        lab.image = tk_img
        lab.pack(expand=True)
    except Exception as e:
        messagebox.showerror(title="提示", message=f"未找到训练日志，请先点击开始训练！\n详情：{str(e)}")

from backend.visual_api import plot_confusion_heatmap

def show_confusion_matrix():
    try:
        img = plot_confusion_heatmap(model_name="resnet50")
        # ========== 等比例缩小配置 ==========
        max_width = 800
        max_height = 520
        img.thumbnail((max_width, max_height))

        from PIL import ImageTk
        tk_img = ImageTk.PhotoImage(img)
        chart_view.image = tk_img
        chart_view.delete(tk.ALL)
        chart_view.create_image(0, 0, anchor="nw", image=tk_img)
    except Exception as e:
        messagebox.showerror("绘图失败", str(e))

# ===================== 图片操作四大按钮业务函数 =====================
def upload_image():
    global current_img_path, photo_obj
    path = filedialog.askopenfilename(
        title="选择犬类图片",
        filetypes=[("图片文件", "*.jpg;*.jpeg;*.png;*.bmp"), ("全部文件", "*.*")]
    )
    if not path:
        return
    current_img_path = path
    img = Image.open(path)
    preview_w = img_label.winfo_width() - 10
    preview_h = img_label.winfo_height() - 10
    if preview_w <= 10:
        preview_w, preview_h = 320, 600
    img.thumbnail((preview_w, preview_h), Image.Resampling.LANCZOS)
    photo_obj = ImageTk.PhotoImage(img)
    img_label.config(image=photo_obj)

def camera_capture():
    global current_img_path, photo_obj, memory_cam_frame
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("错误", "无法打开本机摄像头")
        return
    messagebox.showinfo("操作提示", "按 S 选取当前画面预览，按 Q 关闭摄像头窗口")

    capture_frame = None
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow("摄像头预览", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") or key == ord("S"):
            capture_frame = frame.copy()
            break
        elif key == ord("q") or key == ord("Q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if capture_frame is None:
        messagebox.showinfo("提示", "未选取画面，已取消拍摄")
        return

    # 内存直接转图预览，全程不写入本地文件，规避imwrite保存失败BUG
    img_rgb = cv2.cvtColor(capture_frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img_rgb)
    preview_w = img_label.winfo_width() - 10
    preview_h = img_label.winfo_height() - 10
    if preview_w <= 10:
        preview_w, preview_h = 320, 600
    img.thumbnail((preview_w, preview_h), Image.Resampling.LANCZOS)
    photo_obj = ImageTk.PhotoImage(img)
    img_label.config(image=photo_obj)

    # 标记当前来源为摄像头内存图像
    current_img_path = "IN_MEMORY_CAM"
    memory_cam_frame = capture_frame

def batch_recognize_folder():
    try:
        global batch_result_list
        folder_path = filedialog.askdirectory(title="选择存放图片的文件夹")
        if not folder_path:
            return
        # 筛选图片后缀
        suffix_list = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG")
        file_list = os.listdir(folder_path)
        img_paths = []
        for fname in file_list:
            if fname.endswith(suffix_list):
                full_p = os.path.join(folder_path, fname)
                img_paths.append(full_p)
        if len(img_paths) == 0:
            messagebox.showwarning("提示", "所选文件夹内没有可识别图片")
            return
        batch_result_list.clear()
        limit = min(len(img_paths), 20)
        for p in img_paths[:limit]:
            # 适配新版接口：接收3个返回值 breed, conf, top3
            breed_name, conf, _ = recognizer.recognize(p)
            batch_result_list.append({
                "filename": os.path.basename(p),
                "breed": breed_name,
                "confidence": conf
            })
        # 拼接结果文本
        res_str = "====批量识别结果（最多20张）====\n"
        for item in batch_result_list:
            res_str += f"{item['filename']} → {item['breed']}  置信度：{item['confidence']:.2%}\n"
        messagebox.showinfo("批量识别完成", res_str)
    except Exception as err:
        messagebox.showerror("批量识别异常", str(err))

def start_recognize():
    global current_img_path, memory_cam_frame
    if current_img_path is None:
        messagebox.showwarning("提示", "请先上传图片或使用摄像头拍照")
        return
    breed_name = None
    conf = 0.0
    try:
        if current_img_path == "IN_MEMORY_CAM" and memory_cam_frame is not None:
            # 摄像头内存帧：生成临时文件识别，识别后自动删除
            tmp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temp_path = tmp_file.name
            tmp_file.close()
            cv2.imwrite(temp_path, memory_cam_frame)
            # 适配新版三返回值接口
            breed_name, conf, _ = recognizer.recognize(temp_path)
            os.unlink(temp_path)
        else:
            # 普通文件路径识别（上传图片原有逻辑）
            breed_name, conf, _ = recognizer.recognize(current_img_path)
    except Exception as e:
        messagebox.showerror("识别失败", f"模型推理异常：{str(e)}")
        return

    # ========== 1、填充【识别结果】页面 ==========
    text_result.config(state=tk.NORMAL)
    text_breed_info.config(state=tk.NORMAL)
    text_result.delete(1.0, tk.END)
    text_breed_info.delete(1.0, tk.END)
    breed_info = get_breed_info(breed_name)

    if breed_info is not None:
        text_result.insert(tk.END, f"识别犬种：{breed_info['name_cn']}（{breed_name}）\n")
        text_result.insert(tk.END, f"置信度：{conf:.2%}\n")

        text_breed_info.insert(tk.END, f"原产地：{breed_info['origin']}\n")
        text_breed_info.insert(tk.END, f"体型：{breed_info['size']}\n")
        text_breed_info.insert(tk.END, f"寿命：{breed_info['lifespan']}\n")
        text_breed_info.insert(tk.END, f"标准体重：{breed_info['weight']}\n")
        text_breed_info.insert(tk.END, f"肩高：{breed_info['height']}\n")
        text_breed_info.insert(tk.END, f"性格特点：{breed_info['temperament']}\n")
    else:
        text_result.insert(tk.END, f"识别犬种：{breed_name}\n")
        text_result.insert(tk.END, f"置信度：{conf:.2%}\n")
        text_breed_info.insert(tk.END, "当前品种暂无匹配档案信息\n")

    text_result.config(state=tk.DISABLED)
    text_breed_info.config(state=tk.DISABLED)

    # ========== 2、填充【疾病提示】页面（读取 breeds_data.json 的 health_risks） ==========
    try:
        text_disease.config(state=tk.NORMAL)
        text_disease.delete(1.0, tk.END)
        text_disease.insert(tk.END, "【品种易感疾病风险】\n\n")

        # breed_name 是识别得到的英文品种名
        if breed_name in breeds_all_data:
            breed_info = breeds_all_data[breed_name]
            risk_list = breed_info.get("health_risks", [])
            if risk_list and len(risk_list) > 0:
                for idx, disease in enumerate(risk_list, 1):
                    text_disease.insert(tk.END, f"{idx}. {disease}\n\n")
            else:
                text_disease.insert(tk.END, "该品种暂无明确高发遗传疾病，坚持年度常规体检即可\n")
        else:
            text_disease.insert(tk.END, "未查询到该品种疾病档案，坚持年度常规体检即可\n")

        text_disease.config(state=tk.DISABLED)
    except Exception as e:
        text_disease.config(state=tk.NORMAL)
        text_disease.delete(1.0, tk.END)
        text_disease.insert(tk.END, f"疾病信息读取异常：{str(e)}")
        text_disease.config(state=tk.DISABLED)
    # ========== 3、填充【智能养护】页面 单独捕获异常 ==========
    try:
        care_txt = generate_care_plan(breed_name)
        text_care.config(state=tk.NORMAL)
        text_care.delete(1.0, tk.END)
        out_txt = f"品种：{care_txt['breed']}，年龄阶段：{care_txt['age_stage']}\n"
        out_txt += f"当前体重：{care_txt['weight_kg']}kg，体重判定：{care_txt['health_check']['status']}\n\n"
        out_txt += "=== 疫苗建议 ===\n"
        for v in care_txt["vaccine_advice"]:
            out_txt += f"- {v}\n"
        out_txt += "\n=== 护理要点 ===\n"
        for tip in care_txt["care_tips"]:
            out_txt += f"- {tip}\n"
        out_txt += f"\n=== 饮食建议 ===\n{care_txt['diet_advice']}"
        text_care.insert(tk.END, out_txt)
        text_care.config(state=tk.DISABLED)
    except Exception as e:
        messagebox.showerror("智能养护生成异常", f"{str(e)}")

def dummy_func():
    pass

# ========== 基础窗口配置 ==========
BASE_DIR = frontend_path
root = tk.Tk()
root.title("犬博士宠物品种鉴别系统【任务4独立界面】")
root.geometry("1850x980")

img_display = None
photo_obj = None

# ========== 主左右分栏布局 ==========
main_pane = ttk.PanedWindow(root, orient=tk.HORIZONTAL)
main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

# 左侧面板
left_frame = ttk.Frame(main_pane, width=720)
main_pane.add(left_frame, weight=1)

img_label = ttk.Label(left_frame, text="图片预览区域", relief=tk.SUNKEN)
img_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

btn_frame = ttk.Frame(left_frame)
btn_frame.pack(pady=8)

# 按钮绑定真实业务函数（已修复批量按钮command缺失bug）
btn_upload = ttk.Button(btn_frame, text="上传图片", width=14, command=upload_image)
btn_camera = ttk.Button(btn_frame, text="摄像头拍照", width=14, command=camera_capture)
btn_batch = ttk.Button(btn_frame, text="批量识别文件夹", width=14, command=batch_recognize_folder)
btn_recognize = ttk.Button(btn_frame, text="开始识别", width=14, command=start_recognize)

btn_upload.grid(row=0, column=0, padx=6, pady=4)
btn_camera.grid(row=0, column=1, padx=6, pady=4)
btn_batch.grid(row=1, column=0, padx=6, pady=4)
btn_recognize.grid(row=1, column=1, padx=6, pady=4)

# 右侧标签页面板
right_frame = ttk.Frame(main_pane, width=1100)
main_pane.add(right_frame, weight=2)

tab_control = ttk.Notebook(right_frame)
tab_control.pack(fill=tk.BOTH, expand=True)

# 标签页1：识别结果
tab_result = ttk.Frame(tab_control)
tab_control.add(tab_result, text="识别结果")

ttk.Label(tab_result, text="识别结论", font=("黑体", 16, "bold")).pack(pady=10)
text_result = scrolledtext.ScrolledText(tab_result, height=7, font=("宋体", 11))
text_result.pack(fill=tk.X, padx=8, pady=5)
text_result.insert(tk.END, "识别犬种：\n置信度：")
text_result.config(state=tk.DISABLED)

ttk.Label(tab_result, text="品种详细档案", font=("黑体", 16, "bold")).pack(pady=10)
text_breed_info = scrolledtext.ScrolledText(tab_result, height=9, font=("宋体", 11))
text_breed_info.pack(fill=tk.X, padx=8, pady=5)
text_breed_info.insert(tk.END, "原产地：\n体型：\n寿命：\n标准体重：\n肩高：\n性格特点：")
text_breed_info.config(state=tk.DISABLED)

bar_canvas = tk.Canvas(tab_result, height=220)
bar_canvas.pack(fill=tk.X, padx=8, pady=6)

# 标签页2：疾病提示
tab_disease = ttk.Frame(tab_control)
tab_control.add(tab_disease, text="疾病提示")

text_disease = scrolledtext.ScrolledText(tab_disease, font=("宋体", 11))
text_disease.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)
text_disease.insert(tk.END, "【品种易感疾病风险】\n1. 疾病名称【风险等级】\n   疾病说明\n\n饲养建议：")
text_disease.config(state=tk.DISABLED)

# 标签页3：智能养护
tab_care = ttk.Frame(tab_control)
tab_control.add(tab_care, text="智能养护")

text_care = scrolledtext.ScrolledText(tab_care, font=("宋体", 11))
text_care.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)
text_care.insert(tk.END, "【对应犬种全阶段饲养参考】\n1岁以内 | 幼犬期：\n1-2岁 | 青年期：\n2-7岁 | 成年期：\n7岁以上 | 老年期：")
text_care.config(state=tk.DISABLED)

# 标签页4：模型训练
tab_train = ttk.Frame(tab_control)
tab_control.add(tab_train, text="模型训练")

ttk.Label(tab_train, text="后台模型训练", font=("黑体", 16, "bold")).pack(pady=12)
btn_start_train = ttk.Button(tab_train, text="开始训练", command=start_model_train)
btn_start_train.pack(pady=8)
train_log_box = tk.Text(tab_train, bg="#1a1a1a", fg="#00ee00", font=("Consolas", 10))
train_log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=5)

# 标签页5：可视化图表
tab_chart = ttk.Frame(tab_control)
tab_control.add(tab_chart, text="可视化图表")

chart_btn_frame = ttk.Frame(tab_chart)
chart_btn_frame.pack(pady=10)

btn_curve = ttk.Button(chart_btn_frame, text="训练损失曲线&精度曲线", command=show_train_curve, width=22)
btn_matrix = ttk.Button(chart_btn_frame, text="混淆矩阵", command=show_confusion_matrix, width=16)
btn_bar = ttk.Button(chart_btn_frame, text="数据集样本数量柱状图", command=show_bar_chart, width=22)

btn_curve.grid(row=0, column=0, padx=10)
btn_matrix.grid(row=0, column=1, padx=10)
btn_bar.grid(row=0, column=2, padx=10)

chart_view = tk.Canvas(tab_chart, bg="white")
chart_view.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

# 窗口主循环
if __name__ == "__main__":
    root.mainloop()