"""
微调训练主脚本

使用标准 transformers + peft 进行 Qwen 模型的微调，针对 RTX 4090 显卡进行优化。
使用 LoRA 技术进行参数高效微调。
"""

import json
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset
from utils import load_jsonl, build_prompt
import torch

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")


def load_dataset(filepath: str = "train_dataset.jsonl", tokenizer=None):
    """
    加载训练数据集并转换为HuggingFace Dataset格式
    
    Args:
        filepath: JSONL格式的训练数据文件路径
        tokenizer: 可选的 tokenizer，用于验证数据格式
        
    Returns:
        Dataset: HuggingFace Dataset对象
    """
    print(f"正在加载数据集: {filepath}")
    data = load_jsonl(filepath)
    
    # 构建训练文本（将instruction、input、output组合成完整对话）
    def format_example(example):
        prompt = build_prompt(example["instruction"], example["input"])
        # 添加输出部分
        text = prompt + example["output"] + "<|im_end|>"
        # 确保返回的是字符串类型，并且是纯文本
        text_str = str(text).strip()
        return {"text": text_str}
    
    # 先格式化数据为列表
    formatted_data = []
    for item in data:
        formatted_item = format_example(item)
        formatted_data.append(formatted_item)
    
    # 从格式化后的数据创建 Dataset
    dataset = Dataset.from_list(formatted_data)
    
    # 确保只有 text 列
    if "text" not in dataset.column_names:
        raise ValueError("数据集必须包含 'text' 列")
    
    # 移除其他所有列（只保留 text）
    columns_to_keep = ["text"]
    columns_to_remove = [col for col in dataset.column_names if col not in columns_to_keep]
    if columns_to_remove:
        dataset = dataset.remove_columns(columns_to_remove)
    
    # 验证数据格式
    if len(dataset) > 0:
        sample = dataset[0]
        if "text" not in sample:
            raise ValueError("数据集格式错误：缺少 'text' 字段")
        if not isinstance(sample["text"], str):
            raise ValueError(f"数据集格式错误：'text' 字段应该是字符串，但得到 {type(sample['text'])}")
        print(f"数据样本示例（前100字符）: {sample['text'][:100]}...")
        
        # 如果提供了 tokenizer，验证 tokenization 是否正常
        if tokenizer is not None:
            try:
                test_tokens = tokenizer(sample["text"], truncation=True, max_length=2048)
                print(f"Tokenization 测试成功，token 数量: {len(test_tokens['input_ids'])}")
            except Exception as e:
                print(f"警告: Tokenization 测试失败: {e}")
    
    print(f"数据集加载完成，共 {len(dataset)} 条样本")
    return dataset


def main():
    """主训练函数"""
    print("=" * 60)
    print("开始Qwen3-0.6B模型微调训练")
    print("=" * 60)
    
    # ==================== 步骤1: 加载模型 ====================
    print("\n[步骤1] 加载模型...")
    
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 可修改为其他Qwen模型路径
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    
    # 设置 pad_token（如果不存在）
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 确保 tokenizer 配置正确
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "right"
    
    # 检查是否支持 bfloat16
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    # 加载模型
    # 如果显存不足，可以启用 4-bit 量化（取消注释下面的代码）
    # quantization_config = BitsAndBytesConfig(
    #     load_in_4bit=True,
    #     bnb_4bit_quant_type="nf4",
    #     bnb_4bit_compute_dtype=torch_dtype
    # )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto",
        # quantization_config=quantization_config,  # 如果启用量化，取消注释
    )
    
    # 确保模型处于训练模式（在应用 LoRA 之前）
    model.train()
    
    print("模型加载完成")
    print(f"使用精度: {torch_dtype}")
    print(f"设备: {next(model.parameters()).device}")
    
    # ==================== 步骤2: 配置LoRA参数 ====================
    print("\n[步骤2] 配置LoRA参数...")
    
    # 如果使用了量化，需要准备模型
    # if hasattr(model, 'is_loaded_in_4bit') and model.is_loaded_in_4bit:
    #     model = prepare_model_for_kbit_training(model)
    
    # LoRA (Low-Rank Adaptation) 配置
    lora_config = LoraConfig(
        r=16,  # LoRA秩，16是一个平衡性能和效率的值
        lora_alpha=16,  # LoRA缩放因子，通常等于r
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                       "gate_proj", "up_proj", "down_proj"],  # 目标模块：注意力层和FFN层
        lora_dropout=0.1,  # Dropout率，防止过拟合
        bias="none",  # 不训练bias参数
        task_type="CAUSAL_LM",  # 任务类型，CAUSAL_LM表示因果语言模型
    )
    
    # 应用 LoRA
    model = get_peft_model(model, lora_config)
    
    # 确保模型处于训练模式
    model.train()
    
    # 启用梯度检查点以节省显存
    # 注意：梯度检查点需要在训练参数中配置，而不是在这里直接启用
    # model.gradient_checkpointing_enable()
    
    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print("LoRA配置完成")
    print(f"可训练参数: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"总参数: {total_params:,}")
    
    # 验证可训练参数
    if trainable_params == 0:
        raise RuntimeError("错误：没有可训练的参数！请检查 LoRA 配置。")
    
    # 验证至少有一些参数需要梯度
    has_grad = any(p.requires_grad for p in model.parameters())
    if not has_grad:
        raise RuntimeError("错误：模型参数没有启用梯度！")
    
    # ==================== 步骤3: 加载数据集 ====================
    print("\n[步骤3] 加载训练数据集...")
    train_dataset = load_dataset("train_dataset.jsonl", tokenizer=tokenizer)
    
    # ==================== 步骤4: 配置训练参数 ====================
    print("\n[步骤4] 配置训练参数...")
    
    # 训练参数配置
    # 针对RTX 4090 (24GB显存) 的优化配置
    # 创建 data collator（如果需要）
    # data_collator = DataCollatorForLanguageModeling(
    #     tokenizer=tokenizer,
    #     mlm=False,  # 因果语言模型，不使用 MLM
    # )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",  # 数据集中的文本字段名
        max_seq_length=2048,  # 最大序列长度，与模型加载时保持一致
        packing=False,  # 不打包多个样本到一个序列中
        # data_collator=data_collator,  # 如果需要自定义 collator，取消注释
        args=TrainingArguments(
            per_device_train_batch_size=2,  # 每个设备的批次大小，4090可以设置2-4
            gradient_accumulation_steps=4,  # 梯度累积步数，有效批次大小 = 2 * 4 = 8
            warmup_steps=20,  # 预热步数，学习率从0逐渐增加到设定值
            num_train_epochs=3,  # 训练轮数，可以根据需要调整
            learning_rate=2e-4,  # 学习率，LoRA通常使用较大的学习率
            fp16=not use_bf16,  # 如果支持bfloat16则使用bfloat16，否则使用fp16
            bf16=use_bf16,  # 使用bfloat16精度（RTX 4090支持）
            logging_steps=10,  # 每10步记录一次日志
            optim="adamw_torch",  # 优化器类型
            weight_decay=0.01,  # 权重衰减，防止过拟合
            lr_scheduler_type="cosine",  # 学习率调度器类型，cosine表示余弦退火
            seed=3407,  # 随机种子
            output_dir="outputs",  # 输出目录
            save_strategy="epoch",  # 每个epoch保存一次
            save_total_limit=3,  # 最多保存3个检查点
            report_to="none",  # 不向wandb等平台报告
            dataloader_num_workers=0,  # Windows上建议设置为0
            gradient_checkpointing=True,  # 启用梯度检查点以节省显存
            remove_unused_columns=True,  # 移除未使用的列，避免 collator 问题
        ),
    )
    
    print("训练参数配置完成")
    
    # ==================== 步骤5: 开始训练 ====================
    print("\n[步骤5] 开始训练...")
    print("=" * 60)
    
    # 执行训练
    trainer_stats = trainer.train()
    
    print("=" * 60)
    print("训练完成！")
    print(f"训练损失: {trainer_stats.training_loss:.4f}")
    
    # ==================== 步骤6: 保存模型 ====================
    print("\n[步骤6] 保存模型...")
    
    # 保存LoRA适配器权重
    model.save_pretrained("lora_model")
    tokenizer.save_pretrained("lora_model")
    
    print("模型已保存到 lora_model/ 目录")
    
    # 可选：合并 LoRA 权重到基础模型（用于推理）
    # merged_model = model.merge_and_unload()
    # merged_model.save_pretrained("merged_model")
    # tokenizer.save_pretrained("merged_model")
    
    print("\n训练流程全部完成！")


if __name__ == "__main__":
    main()

