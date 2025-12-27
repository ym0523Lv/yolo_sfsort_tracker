import sys
import cv2
import torch
import numpy as np
import os

from yolov13.ultralytics import YOLO

try:
    from SFSORT.SFSORT import SFSORT
except ImportError:
    print("错误: 找不到 SFSORT，请确认文件夹名字是否为 SFSORT")
    sys.exit()


# ================= 配置区域 (在此处修改参数) =================
class DemoConfig:
    # 1. 视频路径 (可以用数字 0 代表摄像头)
    video_source = "datasets/test.mp4"

    # 2. 检测模型路径
    # model_weights = "runs/train/yolo_muon_exp1/weights/best.pt"
    model_weights = "yolov8n.pt"  # 先用官方权重跑通流程

    # 3. 阈值设置
    conf_thresh = 0.4  # 检测置信度过滤
    class_ids = [2, 5, 7]  # 只跟踪车辆 (COCO: 2=car, 5=bus, 7=truck)

    # 4. SFSORT 参数
    class TrackerArgs:
        def __init__(self):
            self.track_thresh = 0.5
            self.high_thresh = 0.6
            self.match_thresh = 0.8
            self.track_buffer = 30
            self.min_hits = 3


# ==========================================================

def run_tracking():
    cfg = DemoConfig()

    # ---------- 生成 output 文件 ----------
    os.makedirs("results", exist_ok=True)

    input_name = os.path.basename(cfg.video_source)
    base, _ = os.path.splitext(input_name)
    save_path = f"results/{base}_result.mp4"
    print(f"输出视频将保存到: {save_path}")

    # ---------- 初始化 VideoWriter ----------
    cap = cv2.VideoCapture(cfg.video_source)
    if not cap.isOpened():
        print(f"无法打开视频: {cfg.video_source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 120:
        fps = 30

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (w, h))

    # ---------- 初始化模型 ----------
    print(f"正在加载模型: {cfg.model_weights} ...")
    model = YOLO(cfg.model_weights)

    # ---------- 初始化跟踪器 ----------
    tracker_args = vars(cfg.TrackerArgs())
    tracker = SFSORT(tracker_args)

    print("开始跟踪 (按 'q' 退出)...")

    # ======================================================
    # 主循环
    # ======================================================
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # --- A. 检测 ---
        results = model(frame, verbose=False, conf=cfg.conf_thresh)[0]

        detections = []
        if getattr(results, "boxes", None) is not None:
            try:
                boxes_data = results.boxes.data.cpu().numpy()
            except Exception:
                boxes_data = None
            if boxes_data is not None:
                for box in boxes_data:
                    # [x1,y1,x2,y2,conf,cls]
                    if len(box) < 6:
                        continue
                    x1, y1, x2, y2, conf, cls = box[:6]
                    if conf < cfg.conf_thresh:
                        continue
                    if int(cls) in cfg.class_ids:
                        detections.append([float(x1), float(y1), float(x2), float(y2), float(conf)])

        # 转为 numpy
        if len(detections) == 0:
            dets_np = np.empty((0, 5), dtype=float)
        else:
            dets_np = np.asarray(detections, dtype=float)

        # --- B. 分离成 boxes, scores ---
        if dets_np.shape[0] > 0:
            boxes = dets_np[:, :4].astype(float)
            scores = dets_np[:, 4].astype(float)
        else:
            boxes = np.empty((0, 4), dtype=float)
            scores = np.empty((0,), dtype=float)

        # --- 调用 SFSORT 更新 ---
        try:
            raw_results = tracker.update(boxes, scores)
        except Exception as e:
            print("tracker.update 调用失败：", e)
            raw_results = np.array([])

        # --- C. 解析结果 ---
        track_results = []
        if raw_results is not None and len(raw_results) > 0:
            for item in raw_results:
                bbox = item[0]
                tid = item[1]
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                track_results.append([x1, y1, x2, y2, int(tid)])

        # --- D. 画图 ---
        for t in track_results:
            x1, y1, x2, y2 = map(int, t[:4])
            tid = int(t[4])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {tid}",
                        (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)

        # ---------- 保存视频 ----------
        writer.write(frame)

        # ---------- 显示 ----------
        cv2.imshow('Night Tracking System', frame)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"跟踪结束，视频已保存：{save_path}")


# ==========================================================

if __name__ == "__main__":
    run_tracking()