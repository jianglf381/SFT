"""
数据生成脚本 - 生成用于微调的模拟训练数据

该脚本生成500条模拟数据，用于训练模型从自然语言中提取结构化参数。
场景：从用户输入中提取集群信息、集群ID和数据库类型。
"""

import json
import random
from typing import List, Dict

# 预定义的数据库类型
DB_TYPES = ["mysql", "postgresql", "mongodb", "redis", "elasticsearch", "clickhouse", "tidb"]

# 预定义的集群名称前缀和后缀
CLUSTER_PREFIXES = ["my", "prod", "test", "dev", "staging", "backup", "main", "cluster"]
CLUSTER_SUFFIXES = ["cluster", "db", "database", "instance", "service"]

# 预定义的查询意图模板
QUERY_TEMPLATES = [
    "我要查询{cluster_name}集群的规格，一个{db_type}集群",
    "帮我查看{cluster_name}这个{db_type}集群的信息",
    "查询{cluster_name}集群，数据库类型是{db_type}",
    "我想了解{cluster_name}集群的配置，它是{db_type}类型的",
    "请显示{cluster_name}集群详情，{db_type}数据库",
    "获取{cluster_name}集群的规格信息，类型为{db_type}",
    "查看{cluster_name}这个{db_type}集群的详细信息",
    "我需要{cluster_name}集群的数据，它是{db_type}类型",
    "查询{cluster_name}集群，{db_type}数据库集群",
    "帮我获取{cluster_name}集群信息，数据库类型{db_type}",
    "显示{cluster_name}集群，一个{db_type}集群",
    "我想查询{cluster_name}，这是{db_type}类型的集群",
    "请帮我查看{cluster_name}集群，{db_type}数据库",
    "获取{cluster_name}这个{db_type}集群的规格",
    "查询{cluster_name}集群详情，类型是{db_type}",
]


def generate_cluster_name() -> str:
    """
    随机生成集群名称
    
    Returns:
        str: 生成的集群名称，格式如 "my-cluster", "prod-db" 等
    """
    prefix = random.choice(CLUSTER_PREFIXES)
    suffix = random.choice(CLUSTER_SUFFIXES)
    
    # 随机决定是否使用连字符
    if random.random() > 0.5:
        return f"{prefix}-{suffix}"
    else:
        return f"{prefix}{suffix}"


def generate_cluster_id() -> str:
    """
    随机生成集群ID
    
    Returns:
        str: 生成的集群ID，格式如 "cluster-001", "db-12345" 等
    """
    # 生成随机数字ID
    cluster_id_num = random.randint(1, 99999)
    
    # 随机选择ID格式
    formats = [
        f"cluster-{cluster_id_num:05d}",
        f"db-{cluster_id_num}",
        f"id-{cluster_id_num:03d}",
        f"c{cluster_id_num:04d}",
    ]
    return random.choice(formats)


def generate_training_sample() -> Dict:
    """
    生成一条训练样本
    
    Returns:
        Dict: 包含instruction、input、output的训练样本
    """
    cluster_name = generate_cluster_name()
    cluster_id = generate_cluster_id()
    db_type = random.choice(DB_TYPES)
    
    # 随机选择一个查询模板
    template = random.choice(QUERY_TEMPLATES)
    user_input = template.format(cluster_name=cluster_name, db_type=db_type)
    
    # 构建输出JSON
    output_json = {
        "clusterName": cluster_name,
        "clusterId": cluster_id,
        "dbtype": db_type
    }
    
    # 构建ShareGPT格式的数据
    sample = {
        "instruction": "从用户输入中提取集群信息，包括集群名称、集群ID和数据库类型，并以JSON格式输出。",
        "input": user_input,
        "output": json.dumps(output_json, ensure_ascii=False)
    }
    
    return sample


def generate_dataset(num_samples: int = 500) -> List[Dict]:
    """
    生成指定数量的训练样本
    
    Args:
        num_samples: 要生成的样本数量，默认500
        
    Returns:
        List[Dict]: 训练样本列表
    """
    samples = []
    for i in range(num_samples):
        sample = generate_training_sample()
        samples.append(sample)
        if (i + 1) % 50 == 0:
            print(f"已生成 {i + 1}/{num_samples} 条数据")
    
    return samples


def save_to_jsonl(data: List[Dict], filename: str = "train_dataset.jsonl"):
    """
    将数据保存为JSONL格式（每行一个JSON对象）
    
    Args:
        data: 要保存的数据列表
        filename: 输出文件名
    """
    with open(filename, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"数据已保存到 {filename}，共 {len(data)} 条记录")


def main():
    """主函数：生成训练数据集"""
    print("开始生成训练数据...")
    print("=" * 50)
    
    # 生成500条训练数据
    train_data = generate_dataset(500)
    
    # 保存为JSONL格式
    save_to_jsonl(train_data, "train_dataset.jsonl")
    
    # 打印前3条样本作为示例
    print("\n前3条样本示例：")
    print("=" * 50)
    for i, sample in enumerate(train_data[:3], 1):
        print(f"\n样本 {i}:")
        print(f"  输入: {sample['input']}")
        print(f"  输出: {sample['output']}")
    
    print("\n数据生成完成！")


if __name__ == "__main__":
    main()

