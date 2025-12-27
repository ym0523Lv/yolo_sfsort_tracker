import cv2
import numpy as np
import matplotlib.pyplot as plt


def rgb_to_hvi_scientific(image_path):
    # 1. 读取和归一化
    bgr_img = cv2.imread(image_path)
    if bgr_img is None: return
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    img_float = rgb_img.astype(np.float32) / 255.0

    # 2. 计算 HSV 中间量
    hsv_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)  # 注意：OpenCV的H是0-179

    # 关键修改：将 H 转为弧度
    h_degrees = hsv_img[:, :, 0].astype(np.float32) * 2.0  # 恢复到 0-360
    h_radians = np.deg2rad(h_degrees)

    s = hsv_img[:, :, 1].astype(np.float32) / 255.0
    v = hsv_img[:, :, 2].astype(np.float32) / 255.0

    # 3. 计算真正的 HVI (深度学习版)
    # 这里的 H_x 和 H_y 才是 YOLO 需要的特征
    H_x = s * np.cos(h_radians)
    H_y = s * np.sin(h_radians)
    I = v  # 或者用 (R+G+B)/3 也可以，看你论文具体定义，通常用V即可

    # 4. 堆叠用于训练的数据 (H, W, 3)
    # 通道顺序：Hx, Hy, I
    hvi_tensor = np.stack([H_x, H_y, I], axis=2)

    return hvi_tensor

rgb_to_hvi_scientific('datasets/test.jpg')