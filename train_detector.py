from ultralytics import YOLO


# ================= 配置区域 =================
class TrainConfig:
    # 1. 配置文件路径
    # 建议你把 yolov8n.yaml 复制一份重命名为 yolov13_custom.yaml 放在项目根目录
    model_yaml = "yolov8n.yaml"

    # 2. 数据集配置 (你需要自己写一个 night_data.yaml)
    data_yaml = "datasets/night_data.yaml"

    # 3. 训练参数
    project_name = "Night_Tracking_Thesis"
    exp_name = "yolo_muon_exp1"
    epochs = 100
    batch_size = 16
    img_size = 640
    device = 0  # 显卡索引

    # 4. 优化器配置 (创新点)
    optimizer = 'Muon'  # 需要在 trainer.py 中注册
    lr0 = 0.01  # 初始学习率
    momentum = 0.95


# ===========================================

def train():
    cfg = TrainConfig()

    print(f"开始训练: {cfg.exp_name} 使用优化器: {cfg.optimizer}")

    # 从头开始训练 (加载 yaml 结构)
    model = YOLO(cfg.model_yaml)

    # 如果想加载预训练权重微调:
    # model = YOLO("yolov8n.pt")

    try:
        model.train(
            data=cfg.data_yaml,
            epochs=cfg.epochs,
            imgsz=cfg.img_size,
            batch=cfg.batch_size,
            device=cfg.device,
            project=cfg.project_name,
            name=cfg.exp_name,

            # 传递优化器参数
            optimizer=cfg.optimizer,
            lr0=cfg.lr0,
            momentum=cfg.momentum,

            # 其他常用的 trick
            patience=50,  # 早停
            workers=4
        )
    except Exception as e:
        print("\n======== 训练报错 ========")
        print(e)
        print("提示: 如果报错 'Optimizer Muon not found'，请检查是否按照教程修改了 ultralytics/engine/trainer.py")


if __name__ == "__main__":
    train()