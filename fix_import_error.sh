#!/bin/bash

echo "============================================"
echo "修复 transformers/peft 导入错误"
echo "============================================"
echo ""
echo "错误: cannot import name 'PreTrainedModel' from 'transformers'"
echo "原因: transformers 版本太旧或安装损坏"
echo ""

echo "[步骤1] 检查当前版本..."
python -c "import transformers; print('transformers:', transformers.__version__)" 2>/dev/null
python -c "import peft; print('peft:', peft.__version__)" 2>/dev/null

echo ""
echo "[步骤2] 卸载旧版本..."
pip uninstall -y transformers peft accelerate trl

echo ""
echo "[步骤3] 重新安装兼容版本..."
pip install "transformers>=4.40.0,<5.0.0"
pip install "peft>=0.8.0,<1.0.0"
pip install "accelerate>=0.27.0"
pip install "trl>=0.7.0"

echo ""
echo "[步骤4] 验证安装..."
python -c "from transformers import PreTrainedModel; print('✓ PreTrainedModel 导入成功')"
python -c "from peft import LoraConfig, get_peft_model; print('✓ peft 导入成功')"

if [ $? -ne 0 ]; then
    echo "验证失败，请检查错误信息"
    exit 1
fi

echo ""
echo "============================================"
echo "修复完成！现在可以运行 train.py 了"
echo "============================================"

