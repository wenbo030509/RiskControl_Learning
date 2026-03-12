import numpy as np
import pickle
import os
import csv


def generate_nlp_risk_data(n_samples=1000):
    """生成NLP文本风险检测数据
    
    Args:
        n_samples: 样本数量
        
    Returns:
        texts: 文本列表
        labels: 标签列表，0表示正常，1表示风险
    """
    normal_texts = [
        "我想购买一件商品",
        "请问什么时候发货",
        "这个产品质量怎么样",
        "能给我优惠吗",
        "物流速度快吗"
    ]
    
    risky_texts = [
        "加微信发红包",
        "刷单返现",
        "兼职日赚 hundreds",
        "低价购买会员",
        "账号密码共享"
    ]
    
    texts = []
    labels = []
    
    for _ in range(n_samples):
        if np.random.random() > 0.3:
            # 正常文本
            text = np.random.choice(normal_texts)
            labels.append(0)
        else:
            # 风险文本
            text = np.random.choice(risky_texts)
            labels.append(1)
        texts.append(text)
    
    return texts, labels


def save_nlp_risk_data(texts, labels, file_path="data/datasets/nlp_risk_data.pkl"):
    """保存NLP风险数据到文件（同时保存pkl和csv格式）
    
    Args:
        texts: 文本列表
        labels: 标签列表
        file_path: 保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 保存pkl格式
    data = {
        "texts": texts,
        "labels": labels,
        "n_samples": len(texts),
        "description": "NLP文本风险检测数据，用于训练NLP文本风险检测模型"
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"NLP风险数据已保存到: {file_path}")
    
    # 保存csv格式
    csv_path = file_path.replace('.pkl', '.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'text', 'text_length', 'label', 'label_name'])
        
        for i, (text, label) in enumerate(zip(texts, labels)):
            label_name = '正常' if label == 0 else '风险'
            writer.writerow([i, text, len(text), label, label_name])
    
    print(f"NLP风险数据已保存到: {csv_path} (CSV格式，便于阅读)")


def load_nlp_risk_data(file_path="data/datasets/nlp_risk_data.pkl"):
    """从文件加载NLP风险数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        texts: 文本列表
        labels: 标签列表
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"从 {file_path} 加载NLP风险数据，样本数: {data['n_samples']}")
    return data["texts"], data["labels"]


if __name__ == "__main__":
    # 生成示例数据
    texts, labels = generate_nlp_risk_data(n_samples=1000)
    
    # 保存数据
    save_nlp_risk_data(texts, labels)
    
    # 加载数据
    texts_loaded, labels_loaded = load_nlp_risk_data()
    
    print(f"原始数据样本数: {len(texts)}, 加载数据样本数: {len(texts_loaded)}")
    print(f"原始数据标签分布: {np.bincount(labels)}, 加载数据标签分布: {np.bincount(labels_loaded)}")
