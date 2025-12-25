"""
通用工具函数模块

包含JSON解析、Prompt构建等通用功能函数
"""

import json
import re
from typing import Dict, Optional, Any


def extract_json_from_text(text: str) -> Optional[Dict]:
    """
    从文本中提取JSON对象（具有鲁棒性，能处理Markdown code block格式）
    
    该函数能够处理以下格式：
    1. 纯JSON: {"key": "value"}
    2. Markdown代码块: ```json\n{"key": "value"}\n```
    3. 带说明的文本: 这是结果：{"key": "value"}
    
    Args:
        text: 可能包含JSON的文本字符串
        
    Returns:
        Optional[Dict]: 解析出的JSON字典，如果解析失败返回None
    """
    if not text or not isinstance(text, str):
        return None
    
    # 清理文本
    text = text.strip()
    
    # 尝试1: 直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 尝试2: 提取Markdown代码块中的JSON
    # 匹配 ```json ... ``` 或 ``` ... ```
    json_block_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
    matches = re.findall(json_block_pattern, text, re.DOTALL | re.IGNORECASE)
    if matches:
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue
    
    # 尝试3: 查找JSON对象（使用正则表达式匹配 {...}）
    json_obj_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_obj_pattern, text, re.DOTALL)
    if matches:
        # 从最长的匹配开始尝试（更可能是完整的JSON）
        matches.sort(key=len, reverse=True)
        for match in matches:
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue
    
    # 尝试4: 查找JSON数组 [...]
    json_array_pattern = r'\[[^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*\]'
    matches = re.findall(json_array_pattern, text, re.DOTALL)
    if matches:
        matches.sort(key=len, reverse=True)
        for match in matches:
            try:
                result = json.loads(match)
                # 如果结果是数组，尝试取第一个元素
                if isinstance(result, list) and len(result) > 0:
                    return result[0] if isinstance(result[0], dict) else None
            except json.JSONDecodeError:
                continue
    
    return None


def build_prompt(instruction: str, input_text: str) -> str:
    """
    构建训练/推理时的Prompt
    
    Args:
        instruction: 指令文本
        input_text: 用户输入文本
        
    Returns:
        str: 格式化后的完整Prompt
    """
    # 使用Qwen模型的推荐格式
    prompt = f"""<|im_start|>system
{instruction}<|im_end|>
<|im_start|>user
{input_text}<|im_end|>
<|im_start|>assistant
"""
    return prompt


def calculate_accuracy(prediction_json: Optional[Dict], ground_truth_json: Dict) -> Dict[str, Any]:
    """
    计算预测JSON与真实JSON的准确度
    
    比较两个JSON对象的键值对是否完全一致。
    
    Args:
        prediction_json: 模型预测的JSON字典（可能为None）
        ground_truth_json: 真实的JSON字典
        
    Returns:
        Dict: 包含以下字段的字典
            - exact_match: bool, 是否完全匹配
            - key_accuracy: float, 键的准确率（预测中存在的键 / 真实键总数）
            - value_accuracy: float, 值的准确率（正确值的数量 / 总键数）
            - correct_keys: List[str], 正确预测的键列表
            - missing_keys: List[str], 缺失的键列表
            - wrong_values: Dict[str, tuple], 值错误的键（键: (预测值, 真实值)）
    """
    result = {
        "exact_match": False,
        "key_accuracy": 0.0,
        "value_accuracy": 0.0,
        "correct_keys": [],
        "missing_keys": [],
        "wrong_values": {}
    }
    
    # 如果预测为None，返回全0准确率
    if prediction_json is None:
        result["missing_keys"] = list(ground_truth_json.keys())
        return result
    
    # 确保都是字典类型
    if not isinstance(prediction_json, dict) or not isinstance(ground_truth_json, dict):
        return result
    
    # 获取所有键
    truth_keys = set(ground_truth_json.keys())
    pred_keys = set(prediction_json.keys())
    
    # 计算键的准确率
    if len(truth_keys) > 0:
        result["key_accuracy"] = len(truth_keys & pred_keys) / len(truth_keys)
    
    # 找出缺失的键
    result["missing_keys"] = list(truth_keys - pred_keys)
    
    # 比较每个键的值
    correct_value_count = 0
    total_keys = len(truth_keys)
    
    for key in truth_keys:
        if key in pred_keys:
            pred_value = prediction_json[key]
            truth_value = ground_truth_json[key]
            
            # 值比较（支持字符串、数字、布尔值等）
            if pred_value == truth_value:
                correct_value_count += 1
                result["correct_keys"].append(key)
            else:
                result["wrong_values"][key] = (pred_value, truth_value)
        else:
            # 键不存在，值也不正确
            pass
    
    # 计算值的准确率
    if total_keys > 0:
        result["value_accuracy"] = correct_value_count / total_keys
    
    # 判断是否完全匹配
    result["exact_match"] = (
        result["key_accuracy"] == 1.0 and 
        result["value_accuracy"] == 1.0 and
        len(result["wrong_values"]) == 0
    )
    
    return result


def format_accuracy_report(accuracy_result: Dict[str, Any]) -> str:
    """
    格式化准确度报告为可读字符串
    
    Args:
        accuracy_result: calculate_accuracy函数返回的结果
        
    Returns:
        str: 格式化的报告字符串
    """
    lines = []
    lines.append(f"  完全匹配: {'✓' if accuracy_result['exact_match'] else '✗'}")
    lines.append(f"  键准确率: {accuracy_result['key_accuracy']:.2%}")
    lines.append(f"  值准确率: {accuracy_result['value_accuracy']:.2%}")
    
    if accuracy_result['correct_keys']:
        lines.append(f"  正确键: {', '.join(accuracy_result['correct_keys'])}")
    
    if accuracy_result['missing_keys']:
        lines.append(f"  缺失键: {', '.join(accuracy_result['missing_keys'])}")
    
    if accuracy_result['wrong_values']:
        wrong_info = []
        for key, (pred, truth) in accuracy_result['wrong_values'].items():
            wrong_info.append(f"{key}(预测:{pred}, 真实:{truth})")
        lines.append(f"  错误值: {', '.join(wrong_info)}")
    
    return "\n".join(lines)


def load_jsonl(filepath: str) -> list:
    """
    加载JSONL格式的文件
    
    Args:
        filepath: JSONL文件路径
        
    Returns:
        list: 解析后的数据列表
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

