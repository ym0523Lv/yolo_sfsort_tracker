import sys
import os
import torch
import numpy as np

sys.path.append(os.path.join(os.getcwd(), 'yolov13'))
sys.path.append(os.path.join(os.getcwd(), 'SFSORT'))

from ultralytics import YOLO
from SFSORT.SFSORT import SFSORT


class NightTracker:
    def __init__(self, detector_weights, tracker_args):
        # 1. 初始化 YOLOv13
        self.detector = YOLO(detector_weights)

        # 2. 初始化 SFSORT
        self.tracker = SFSORT(tracker_args)

    def process_frame(self, frame):
        """
        处理单帧：检测 -> 跟踪
        """
        # --- A. 检测 ---
        # 针对夜间，可以在这里加你的图像增强创新点

        results = self.detector(frame, verbose=False)[0]

        # 将 YOLO 格式转为 SFSORT 需要的格式 [x1, y1, x2, y2, score, class_id]
        dets = []
        if results.boxes:
            for box in results.boxes.data.cpu().numpy():
                x1, y1, x2, y2, conf, cls = box
                # 假设只跟踪车辆 (class_id 根据数据集定)
                if conf > 0.3:
                    dets.append([x1, y1, x2, y2, conf, cls])

        dets = np.array(dets)

        # --- B. 跟踪 ---
        # SFSORT update 通常需要 (dets, image)
        # 这里的 output 格式通常是 [x1, y1, x2, y2, track_id, class_id, ...]
        tracker_outputs = self.tracker.update(dets, frame)

        return tracker_outputs