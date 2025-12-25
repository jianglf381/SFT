# 依赖安装说明

本项目使用标准的 **transformers + peft** 进行模型微调，不再依赖 Unsloth。

## 快速安装

### 方法1：使用安装脚本（推荐）

**Windows:**
```bash
install_dependencies.bat
```

**Linux/Mac:**
```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
```

### 方法2：手动安装

#### 步骤1：安装 PyTorch CUDA 版本

根据您的 CUDA 版本选择对应的安装命令：

**CUDA 11.8:**
```bash
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1:**
```bash
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**CUDA 12.4:**
```bash
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**不确定 CUDA 版本？**
访问 https://pytorch.org/get-started/locally/ 获取最新的安装命令

#### 步骤2：验证 PyTorch CUDA 安装

```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}'); print(f'CUDA版本: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
```

应该看到：
- `PyTorch版本: 2.x.x`
- `CUDA可用: True`
- `CUDA版本: 11.8` 或 `12.1` 等

#### 步骤3：安装其他依赖

```bash
pip install -r requirements.txt
```

## 检查 CUDA 和 GPU

### 检查 NVIDIA 驱动
```bash
nvidia-smi
```

### 检查 PyTorch CUDA 支持
```python
import torch
print(torch.cuda.is_available())  # 应该返回 True
print(torch.cuda.device_count())  # 应该显示 GPU 数量
print(torch.cuda.get_device_name(0))  # 显示 GPU 名称
```

## 常见问题

### Q: 遇到 `TypeError: Trainer.__init__() got an unexpected keyword argument 'processing_class'` 错误？

A: 这是 trl 和 transformers 版本不兼容导致的。解决方法：

**方法1：使用修复脚本（推荐）**
```bash
# Windows
fix_trl_compatibility.bat

# Linux/Mac
chmod +x fix_trl_compatibility.sh
./fix_trl_compatibility.sh
```

**方法2：手动修复**
```bash
# 卸载不兼容的版本
pip uninstall -y transformers trl accelerate peft

# 安装兼容的版本组合
pip install transformers==4.40.2
pip install accelerate==0.30.1
pip install peft==0.10.0
pip install trl==0.8.6
```

### Q: 遇到 `ImportError: cannot import name 'PreTrainedModel' from 'transformers'` 错误？

A: 这通常是因为 transformers 版本太旧或安装损坏。解决方法：

**方法1：使用修复脚本（推荐）**
```bash
# Windows
fix_import_error.bat

# Linux/Mac
chmod +x fix_import_error.sh
./fix_import_error.sh
```

**方法2：手动修复**
```bash
# 卸载旧版本
pip uninstall -y transformers peft accelerate trl

# 重新安装兼容版本
pip install transformers>=4.40.0,<5.0.0
pip install peft>=0.8.0,<1.0.0
pip install accelerate>=0.27.0
pip install trl>=0.7.0
```

### Q: 我已经安装了 torch，为什么还是报错？
A: 
1. 默认的 `pip install torch` 安装的是 CPU 版本。需要从 PyTorch 官方源安装 CUDA 版本。
2. 确保 PyTorch 版本 >= 2.0.0

### Q: 如何升级已安装的 PyTorch？
A: 
```bash
# 先卸载旧版本
pip uninstall torch torchvision torchaudio

# 然后安装新版本（根据您的 CUDA 版本选择）
pip install torch>=2.0.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Q: 显存不足怎么办？
A: 
可以在 `train.py` 中启用 4-bit 量化来节省显存：
1. 取消注释 `BitsAndBytesConfig` 相关代码
2. 取消注释 `quantization_config` 参数
3. 取消注释 `prepare_model_for_kbit_training` 相关代码

### Q: 安装时看到 xformers 依赖冲突警告怎么办？
A: 
这个警告通常可以**安全忽略**，因为：
1. 训练脚本不直接依赖 xformers
2. xformers 是可选的优化库，不是必需的
3. 即使有这个警告，训练脚本仍然可以正常运行

### Q: 安装后仍然报错怎么办？
A: 
1. 确认 PyTorch CUDA 版本与系统 CUDA 版本兼容
2. 重启 Python 环境
3. 检查环境变量 `CUDA_VISIBLE_DEVICES`
4. 尝试重新安装：`pip uninstall torch torchvision torchaudio` 然后重新安装
5. 忽略 xformers 相关的依赖警告（不影响功能）

## 项目依赖

- **PyTorch**: >= 2.0.0 (需要 CUDA 版本)
- **transformers**: >= 4.40.0
- **peft**: >= 0.8.0
- **trl**: >= 0.7.0
- **accelerate**: >= 0.27.0
- **datasets**: >= 2.14.0
- **bitsandbytes**: >= 0.41.0 (可选，用于 4-bit 量化)

## 使用说明

1. **训练模型**:
   ```bash
   python train.py
   ```

2. **评估模型**:
   ```bash
   python evaluate.py
   ```

3. **生成训练数据**:
   ```bash
   python data_gen.py
   ```

## 技术栈

- **模型加载**: `transformers.AutoModelForCausalLM`
- **LoRA 微调**: `peft.LoraConfig` + `peft.get_peft_model`
- **训练框架**: `trl.SFTTrainer`
- **量化支持**: `bitsandbytes` (可选)
