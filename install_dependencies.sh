#!/bin/bash

echo "============================================"
echo "安装依赖包"
echo "============================================"
echo ""

echo "[步骤1] 检查 CUDA 版本..."
nvidia-smi
if [ $? -ne 0 ]; then
    echo "警告: 无法检测到 NVIDIA GPU 或 CUDA 驱动"
    echo "请确保已安装 NVIDIA 驱动和 CUDA"
    exit 1
fi

echo ""
echo "[步骤2] 安装 PyTorch (CUDA 12.1 版本, >= 2.0.0)..."
echo "如果您的 CUDA 版本不是 12.1，请修改此脚本"
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo ""
echo "[步骤3] 验证 PyTorch CUDA 安装..."
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

if [ $? -ne 0 ]; then
    echo "PyTorch 安装失败或 CUDA 不可用"
    exit 1
fi

echo ""
echo "[步骤4] 安装其他依赖包..."
pip install -r requirements.txt

echo ""
echo "[步骤5] 检查依赖冲突..."
pip check

echo ""
echo "============================================"
echo "安装完成！"
echo "============================================"

