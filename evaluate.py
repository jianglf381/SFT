"""
评估脚本 - 对比Base模型和Finetuned模型的性能

该脚本实现以下功能：
1. 加载Base模型和Finetuned模型（加载LoRA权重）
2. 在20条测试用例上进行推理
3. 记录每条数据的处理耗时
4. 计算JSON解析成功率和准确率
5. 输出美观的对比报告
"""

import json
import time
from typing import List, Dict, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from utils import (
    extract_json_from_text,
    calculate_accuracy,
    format_accuracy_report,
    build_prompt
)
import torch
from tabulate import tabulate

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")


def generate_test_cases(num_cases: int = 20) -> List[Dict]:
    """
    生成测试用例（与训练集不重叠）
    
    Args:
        num_cases: 测试用例数量
        
    Returns:
        List[Dict]: 测试用例列表，每个用例包含input和expected_output
    """
    # 使用不同的模板和词汇，确保与训练集不重叠
    test_templates = [
        "请帮我查询{cluster_name}集群，这是一个{db_type}数据库集群",
        "我需要获取{cluster_name}集群的详细信息，数据库类型为{db_type}",
        "展示{cluster_name}集群的配置，{db_type}类型",
        "获取{cluster_name}这个{db_type}集群的相关信息",
        "查询{cluster_name}集群数据，{db_type}数据库",
    ]
    
    # 使用不同的集群名称和ID格式
    test_clusters = [
        ("query-cluster", "query-001"),
        ("search-db", "search-12345"),
        ("analyze-instance", "analyze-999"),
        ("monitor-service", "monitor-2024"),
        ("backup-cluster", "backup-888"),
        ("archive-db", "archive-777"),
        ("temp-cluster", "temp-666"),
        ("cache-instance", "cache-555"),
        ("log-service", "log-444"),
        ("meta-cluster", "meta-333"),
    ]
    
    test_db_types = ["mysql", "postgresql", "mongodb", "redis", "elasticsearch"]
    
    test_cases = []
    for i in range(num_cases):
        cluster_name, cluster_id = test_clusters[i % len(test_clusters)]
        db_type = test_db_types[i % len(test_db_types)]
        template = test_templates[i % len(test_templates)]
        
        user_input = template.format(cluster_name=cluster_name, db_type=db_type)
        expected_output = {
            "clusterName": cluster_name,
            "clusterId": cluster_id,
            "dbtype": db_type
        }
        
        test_cases.append({
            "input": user_input,
            "expected_output": expected_output
        })
    
    return test_cases


def load_base_model():
    """
    加载Base模型（原始未微调模型）
    
    Returns:
        Tuple: (model, tokenizer)
    """
    print("正在加载Base模型...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 可修改为其他Qwen模型路径
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 检查是否支持 bfloat16
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    # 加载模型（推理模式）
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    model.eval()  # 设置为评估模式
    
    print("Base模型加载完成")
    return model, tokenizer


def load_finetuned_model():
    """
    加载Finetuned模型（加载LoRA权重）
    
    Returns:
        Tuple: (model, tokenizer)
    """
    print("正在加载Finetuned模型...")
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 可修改为其他Qwen模型路径
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # 检查是否支持 bfloat16
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
    
    # 先加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    
    # 加载LoRA权重
    model = PeftModel.from_pretrained(base_model, "lora_model")
    model.eval()  # 设置为评估模式
    
    print("Finetuned模型加载完成")
    return model, tokenizer


def inference_single(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> Tuple[str, float]:
    """
    对单个输入进行推理并计时
    
    Args:
        model: 模型对象
        tokenizer: 分词器
        prompt: 输入提示词
        max_new_tokens: 最大生成token数
        
    Returns:
        Tuple[str, float]: (生成的文本, 耗时(毫秒))
    """
    # 编码输入
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # 记录开始时间
    start_time = time.time()
    
    # 生成输出
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # 低温度以获得更确定性的输出
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    # 记录结束时间
    end_time = time.time()
    
    # 解码输出（只取新生成的部分）
    generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    
    # 计算耗时（毫秒）
    elapsed_ms = (end_time - start_time) * 1000
    
    return generated_text, elapsed_ms


def evaluate_model(model, tokenizer, test_cases: List[Dict], model_name: str = "Model") -> Dict:
    """
    评估模型在测试集上的表现
    
    Args:
        model: 模型对象
        tokenizer: 分词器
        test_cases: 测试用例列表
        model_name: 模型名称（用于日志）
        
    Returns:
        Dict: 评估结果，包含准确率、成功率、平均耗时等
    """
    print(f"\n正在评估 {model_name}...")
    
    results = {
        "model_name": model_name,
        "total_cases": len(test_cases),
        "successful_parses": 0,  # 成功解析JSON的数量
        "exact_matches": 0,  # 完全匹配的数量
        "total_key_accuracy": 0.0,  # 键准确率总和
        "total_value_accuracy": 0.0,  # 值准确率总和
        "total_time_ms": 0.0,  # 总耗时（毫秒）
        "detailed_results": []  # 详细结果列表
    }
    
    for i, test_case in enumerate(test_cases, 1):
        user_input = test_case["input"]
        expected_output = test_case["expected_output"]
        
        # 构建prompt
        prompt = build_prompt(
            "从用户输入中提取集群信息，包括集群名称、集群ID和数据库类型，并以JSON格式输出。",
            user_input
        )
        
        # 进行推理
        generated_text, elapsed_ms = inference_single(model, tokenizer, prompt)
        results["total_time_ms"] += elapsed_ms
        
        # 提取JSON
        predicted_json = extract_json_from_text(generated_text)
        
        # 计算准确度
        accuracy_result = calculate_accuracy(predicted_json, expected_output)
        
        # 更新统计
        if predicted_json is not None:
            results["successful_parses"] += 1
        
        if accuracy_result["exact_match"]:
            results["exact_matches"] += 1
        
        results["total_key_accuracy"] += accuracy_result["key_accuracy"]
        results["total_value_accuracy"] += accuracy_result["value_accuracy"]
        
        # 保存详细结果
        results["detailed_results"].append({
            "case_id": i,
            "input": user_input,
            "expected": expected_output,
            "predicted": predicted_json,
            "time_ms": elapsed_ms,
            "accuracy": accuracy_result
        })
        
        if i % 5 == 0:
            print(f"  已评估 {i}/{len(test_cases)} 条用例")
    
    # 计算平均值
    results["parse_success_rate"] = results["successful_parses"] / results["total_cases"]
    results["exact_match_rate"] = results["exact_matches"] / results["total_cases"]
    results["avg_key_accuracy"] = results["total_key_accuracy"] / results["total_cases"]
    results["avg_value_accuracy"] = results["total_value_accuracy"] / results["total_cases"]
    results["avg_time_ms"] = results["total_time_ms"] / results["total_cases"]
    
    return results


def print_comparison_report(base_results: Dict, finetuned_results: Dict):
    """
    打印美观的对比报告
    
    Args:
        base_results: Base模型的评估结果
        finetuned_results: Finetuned模型的评估结果
    """
    print("\n" + "=" * 80)
    print("模型性能对比报告")
    print("=" * 80)
    
    # 构建对比表格
    table_data = [
        ["指标", "Base模型", "Finetuned模型", "提升"],
        ["-" * 20, "-" * 20, "-" * 20, "-" * 20],
        [
            "JSON解析成功率",
            f"{base_results['parse_success_rate']:.2%}",
            f"{finetuned_results['parse_success_rate']:.2%}",
            f"{(finetuned_results['parse_success_rate'] - base_results['parse_success_rate']):.2%}"
        ],
        [
            "完全匹配率",
            f"{base_results['exact_match_rate']:.2%}",
            f"{finetuned_results['exact_match_rate']:.2%}",
            f"{(finetuned_results['exact_match_rate'] - base_results['exact_match_rate']):.2%}"
        ],
        [
            "平均键准确率",
            f"{base_results['avg_key_accuracy']:.2%}",
            f"{finetuned_results['avg_key_accuracy']:.2%}",
            f"{(finetuned_results['avg_key_accuracy'] - base_results['avg_key_accuracy']):.2%}"
        ],
        [
            "平均值准确率",
            f"{base_results['avg_value_accuracy']:.2%}",
            f"{finetuned_results['avg_value_accuracy']:.2%}",
            f"{(finetuned_results['avg_value_accuracy'] - base_results['avg_value_accuracy']):.2%}"
        ],
        [
            "平均耗时 (ms)",
            f"{base_results['avg_time_ms']:.2f}",
            f"{finetuned_results['avg_time_ms']:.2f}",
            f"{(finetuned_results['avg_time_ms'] - base_results['avg_time_ms']):.2f}"
        ],
        [
            "总耗时 (ms)",
            f"{base_results['total_time_ms']:.2f}",
            f"{finetuned_results['total_time_ms']:.2f}",
            f"{(finetuned_results['total_time_ms'] - base_results['total_time_ms']):.2f}"
        ],
    ]
    
    print(tabulate(table_data, headers="firstrow", tablefmt="grid"))
    
    # 打印详细结果（前5条）
    print("\n" + "=" * 80)
    print("详细结果示例（前5条测试用例）")
    print("=" * 80)
    
    for i in range(min(5, len(base_results['detailed_results']))):
        base_case = base_results['detailed_results'][i]
        finetuned_case = finetuned_results['detailed_results'][i]
        
        print(f"\n测试用例 {i + 1}:")
        print(f"  输入: {base_case['input']}")
        print(f"  期望输出: {base_case['expected']}")
        print(f"\n  Base模型:")
        print(f"    预测: {base_case['predicted']}")
        print(f"    耗时: {base_case['time_ms']:.2f} ms")
        print(f"    {format_accuracy_report(base_case['accuracy'])}")
        print(f"\n  Finetuned模型:")
        print(f"    预测: {finetuned_case['predicted']}")
        print(f"    耗时: {finetuned_case['time_ms']:.2f} ms")
        print(f"    {format_accuracy_report(finetuned_case['accuracy'])}")
        print("-" * 80)


def save_results_to_json(base_results: Dict, finetuned_results: Dict, filename: str = "evaluation_results.json"):
    """
    保存评估结果到JSON文件
    
    Args:
        base_results: Base模型的评估结果
        finetuned_results: Finetuned模型的评估结果
        filename: 输出文件名
    """
    # 移除详细结果中的accuracy对象（包含函数等不可序列化内容）
    def clean_results(results):
        cleaned = results.copy()
        cleaned['detailed_results'] = []
        for detail in results['detailed_results']:
            cleaned_detail = detail.copy()
            # 只保留可序列化的accuracy信息
            cleaned_detail['accuracy'] = {
                'exact_match': detail['accuracy']['exact_match'],
                'key_accuracy': detail['accuracy']['key_accuracy'],
                'value_accuracy': detail['accuracy']['value_accuracy'],
                'correct_keys': detail['accuracy']['correct_keys'],
                'missing_keys': detail['accuracy']['missing_keys'],
                'wrong_values': {k: (str(v[0]), str(v[1])) for k, v in detail['accuracy']['wrong_values'].items()}
            }
            cleaned['detailed_results'].append(cleaned_detail)
        return cleaned
    
    output = {
        "base_model": clean_results(base_results),
        "finetuned_model": clean_results(finetuned_results)
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n评估结果已保存到 {filename}")


def main():
    """主评估函数"""
    print("=" * 80)
    print("开始模型评估")
    print("=" * 80)
    
    # 生成测试用例
    print("\n[步骤1] 生成测试用例...")
    test_cases = generate_test_cases(20)
    print(f"已生成 {len(test_cases)} 条测试用例")
    
    # 加载Base模型并评估
    print("\n[步骤2] 评估Base模型...")
    base_model, base_tokenizer = load_base_model()
    base_results = evaluate_model(base_model, base_tokenizer, test_cases, "Base模型")
    
    # 释放Base模型显存
    del base_model, base_tokenizer
    torch.cuda.empty_cache()
    
    # 加载Finetuned模型并评估
    print("\n[步骤3] 评估Finetuned模型...")
    finetuned_model, finetuned_tokenizer = load_finetuned_model()
    finetuned_results = evaluate_model(finetuned_model, finetuned_tokenizer, test_cases, "Finetuned模型")
    
    # 打印对比报告
    print_comparison_report(base_results, finetuned_results)
    
    # 保存结果
    save_results_to_json(base_results, finetuned_results)
    
    print("\n" + "=" * 80)
    print("评估完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()

