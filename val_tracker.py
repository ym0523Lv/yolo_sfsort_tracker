import sys
import os
import numpy as np
import glob
import cv2
from tqdm import tqdm

from ultralytics import YOLO

try:
    from SFSORT.sfsort import SFSORT
except ImportError:
    pass


# ================= 配置区域 =================
class ValConfig:
    # 1. 验证集根目录 (假设是 MOT 格式，里面有 MOT17-01 等文件夹)
    data_root = "datasets/MOT_night_val/images"

    # 2. 结果保存目录
    output_dir = "output/val_results"

    # 3. 模型路径
    model_weights = "runs/train/yolo_muon_exp1/weights/best.pt"

    # 4. SFSORT 参数
    class TrackerArgs:
        def __init__(self):
            self.track_thresh = 0.4
            self.high_thresh = 0.6
            self.match_thresh = 0.8
            self.track_buffer = 30
            self.min_hits = 3


# ===========================================

def validate():
    cfg = ValConfig()
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 加载模型
    model = YOLO(cfg.model_weights)

    # 获取所有序列文件夹 (假设目录结构是 data_root/seq_name/*.jpg)
    # 如果你的结构不同，请修改这里的 glob
    seq_dirs = glob.glob(os.path.join(cfg.data_root, "*"))

    for seq_dir in seq_dirs:
        if not os.path.isdir(seq_dir): continue

        seq_name = os.path.basename(seq_dir)
        print(f"正在处理序列: {seq_name} ...")

        # 每个序列必须重新初始化跟踪器，重置 ID
        tracker = SFSORT(cfg.TrackerArgs())

        img_files = sorted(glob.glob(os.path.join(seq_dir, "*.jpg")))
        results_lines = []

        for frame_idx, img_path in enumerate(tqdm(img_files)):
            frame = cv2.imread(img_path)

            # 1. 检测
            results = model(frame, verbose=False, conf=0.1)[0]
            dets = []
            if results.boxes:
                for box in results.boxes.data.cpu().numpy():
                    x1, y1, x2, y2, conf, cls = box
                    # 假设只验证汽车 (class_id=2)
                    if int(cls) == 2:
                        dets.append([x1, y1, x2, y2, conf, cls])
            dets = np.array(dets)

            # 2. 跟踪 (必须传入 update，即使 dets 为空)
            if len(dets) == 0:
                # SFSORT 如果不能处理空输入，需要根据源码调整，这里假设它可以或者我们传空数组
                # 为了安全起见，通常需要构造一个空的 array
                raw_results = []
                # 注意：如果 SFSORT 内部没有处理空输入的逻辑，可能会报错，需要去源码加 try-except
            else:
                raw_results = tracker.update(dets, frame)

            # 3. 结果解析与写入
            if raw_results is not None and len(raw_results) > 0:
                for item in raw_results:
                    # 解析 [[x1,y1,x2,y2], id]
                    bbox = item[0]
                    tid = int(item[1])

                    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]

                    # 转为 MOT 格式 (x, y, w, h)
                    w = x2 - x1
                    h = y2 - y1

                    # 格式: frame_id, id, x, y, w, h, conf, -1, -1, -1
                    line = f"{frame_idx + 1},{tid},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},1,-1,-1,-1"
                    results_lines.append(line)

        # 保存该序列的 txt
        out_file = os.path.join(cfg.output_dir, f"{seq_name}.txt")
        with open(out_file, 'w') as f:
            f.write('\n'.join(results_lines))

    print(f"验证完成，结果保存在 {cfg.output_dir}")


if __name__ == "__main__":
    validate()