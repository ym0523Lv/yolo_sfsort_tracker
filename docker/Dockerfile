# 基础镜像：PyTorch + CUDA
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /workspace

# 安装系统库 (OpenCV 和 画图需要)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    git \
    vim \
    && rm -rf /var/lib/apt/lists/*

# 复制项目根目录下的 requirements.txt
COPY requirements.txt .

# 安装 Python 依赖
RUN pip install --no-cache-dir -r requirements.txt

# 设置 PYTHONPATH
ENV PYTHONPATH="${PYTHONPATH}:/workspace/yolov13:/workspace/SFSORT:/workspace/Muon"