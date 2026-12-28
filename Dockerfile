FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4

WORKDIR /app

# 安装 CPU 版 PyTorch：+cpu 锁定官方 CPU wheel，其余依赖走清华 PyPI 镜像避免 files.pythonhosted.org 超时
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    torch==2.5.1+cpu torchvision==0.20.1+cpu

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 5 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

COPY serve.py .
COPY deploy/ ./deploy/
COPY runs/vit_catdog/best.pt ./runs/vit_catdog/best.pt

EXPOSE 8000
CMD ["python", "serve.py", "--onnx", "./deploy/model.onnx", "--host", "0.0.0.0", "--port", "8000"]
