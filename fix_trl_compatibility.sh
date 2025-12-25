#!/bin/bash

echo "============================================"
echo "修复 trl/transformers 兼容性问题"
echo "============================================"
echo ""
echo "错误: Trainer.__init__() got an unexpected keyword argument 'processing_class'"
echo "原因: trl 和 transformers 版本不兼容"
echo ""

echo "[步骤1] 检查当前版本..."
python -c "import transformers; print('transformers:', transformers.__version__)" 2>/dev/null
python -c "import trl; print('trl:', trl.__version__)" 2>/dev/null

echo ""
echo "[步骤2] 卸载不兼容的版本..."
pip uninstall -y transformers trl accelerate peft

echo ""
echo "[步骤3] 安装兼容的版本组合..."
echo "使用经过测试的稳定版本组合"
pip install transformers==4.40.2
pip install accelerate==0.30.1
pip install peft==0.10.0
pip install trl==0.8.6

echo ""
echo "[步骤4] 验证安装..."
python -c "from transformers import Trainer; print('✓ Trainer 导入成功')"
python -c "from trl import SFTTrainer; print('✓ SFTTrainer 导入成功')"

if [ $? -ne 0 ]; then
    echo "验证失败，请检查错误信息"
    exit 1
fi

echo ""
echo "============================================"
echo "修复完成！现在可以运行 train.py 了"
echo "============================================"

