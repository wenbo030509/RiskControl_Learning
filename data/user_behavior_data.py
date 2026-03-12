import numpy as np
import pickle
import os
import csv


def generate_user_behavior_data(n_samples=1000):
    """生成用户行为序列数据
    
    Args:
        n_samples: 样本数量
        
    Returns:
        X: 用户行为序列列表
        y: 标签列表，0表示正常，1表示异常
    """
    X = []
    y = []
    
    for _ in range(n_samples):
        # 正常用户行为序列
        if np.random.random() > 0.3:
            sequence = [np.random.randint(1, 100) for _ in range(np.random.randint(10, 50))]
            y.append(0)  # 正常
        else:
            # 异常用户行为序列
            sequence = [np.random.randint(100, 200) for _ in range(np.random.randint(5, 20))]
            y.append(1)  # 异常
        X.append(sequence)
    
    return X, y


def save_user_behavior_data(X, y, file_path="data/datasets/user_behavior_data.pkl"):
    """保存用户行为数据到文件（同时保存pkl和csv格式）
    
    Args:
        X: 用户行为序列列表
        y: 标签列表
        file_path: 保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 保存pkl格式
    data = {
        "X": X,
        "y": y,
        "n_samples": len(X),
        "description": "用户行为序列数据，用于训练用户行为序列模型"
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"用户行为数据已保存到: {file_path}")
    
    # 保存csv格式
    csv_path = file_path.replace('.pkl', '.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'sequence', 'sequence_length', 'label', 'label_name'])
        
        for i, (sequence, label) in enumerate(zip(X, y)):
            sequence_str = '|'.join(map(str, sequence))
            label_name = '正常' if label == 0 else '异常'
            writer.writerow([i, sequence_str, len(sequence), label, label_name])
    
    print(f"用户行为数据已保存到: {csv_path} (CSV格式，便于阅读)")


def load_user_behavior_data(file_path="data/datasets/user_behavior_data.pkl"):
    """从文件加载用户行为数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        X: 用户行为序列列表
        y: 标签列表
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"从 {file_path} 加载用户行为数据，样本数: {data['n_samples']}")
    return data["X"], data["y"]


if __name__ == "__main__":
    # 生成示例数据
    X, y = generate_user_behavior_data(n_samples=1000)
    
    # 保存数据
    save_user_behavior_data(X, y)
    
    # 加载数据
    X_loaded, y_loaded = load_user_behavior_data()
    
    print(f"原始数据样本数: {len(X)}, 加载数据样本数: {len(X_loaded)}")
    print(f"原始数据标签分布: {np.bincount(y)}, 加载数据标签分布: {np.bincount(y_loaded)}")
