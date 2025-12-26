import os
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from utils import load_jsonl, build_prompt

# ==================== 配置区 ====================
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_PATH = "train_dataset.jsonl"
OUTPUT_DIR = "./outputs"

def load_custom_dataset(tokenizer):
    """加载、构建并预处理（tokenize）数据集"""
    print(f"正在加载数据集: {DATA_PATH}")
    raw_data = load_jsonl(DATA_PATH)
    
    formatted_texts = []
    for example in raw_data:
        prompt = build_prompt(example["instruction"], example["input"])
        full_text = f"{prompt}{example['output']}<|im_end|>"
        formatted_texts.append(full_text)
    
    print("正在对数据进行 tokenization...")
    tokenized_results = tokenizer(
        formatted_texts,
        truncation=True,
        padding=False, # 不在这里 padding，DataCollator 会在 batching 时做
        max_length=1024,
        return_attention_mask=False, # DataCollatorForLanguageModeling 默认不使用 attention_mask
        add_special_tokens=False, # Qwen 的 build_prompt 应已包含
    )

    # 创建 Dataset，只包含 input_ids
    # 对于因果语言建模，labels 通常就是 input_ids
    dataset_dict = {
        "input_ids": tokenized_results["input_ids"],
        # "attention_mask": tokenized_results["attention_mask"], # DataCollatorForLanguageModeling 通常不需要
    }
    return Dataset.from_dict(dataset_dict)

def main():
    # 1. 加载 Tokenizer
    print("[步骤1] 加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 2. 加载模型
    print("[步骤2] 加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    # 3. LoRA 设置
    print("[步骤3] 配置 LoRA 层...")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. 加载并预处理数据集
    print("[步骤4] 加载并预处理数据集...")
    train_dataset = load_custom_dataset(tokenizer)

    # 5. 配置训练参数
    print("[步骤5] 配置训练参数...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        num_train_epochs=3,
        logging_steps=5,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        optim="adamw_torch_fused",
        # Trainer 的配置
        remove_unused_columns=False, # 虽然 DataCollator 只用 input_ids，但设为 False 以防万一
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # 6. 创建 DataCollator
    # DataCollatorForLanguageModeling 会自动处理 causal LM 的 labels 问题
    # mlm=False 表示是因果语言建模 (CLM)，即 labels = input_ids
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False, # 关键：设置为 False 以进行因果语言建模
    )

    # 7. 启动 Trainer
    print("[步骤7] 开始微调...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset, # 包含 'input_ids' 列
        data_collator=data_collator, # 使用指定的 collator
        tokenizer=tokenizer, # 提供给 collator
    )

    trainer.train()

    # 8. 保存结果
    print(f"正在保存微调后的 LoRA 权重至 {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("训练圆满完成！")

if __name__ == "__main__":
    main()