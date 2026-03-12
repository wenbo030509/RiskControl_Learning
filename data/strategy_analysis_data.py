import numpy as np
import pickle
import os
import csv


def generate_strategy_analysis_data(n_samples=1000):
    """生成策略分析数据
    
    Args:
        n_samples: 样本数量
        
    Returns:
        X: 特征矩阵
        y: 标签数组，0表示正常，1表示风险
        feature_names: 特征名称列表
    """
    np.random.seed(42)
    
    # 特征：用户行为特征、交易特征、设备特征等
    n_features = 20
    X = np.random.randn(n_samples, n_features)
    
    # 标签：0-正常，1-风险
    y = np.zeros(n_samples)
    
    # 构造风险样本
    risk_indices = np.random.choice(n_samples, size=int(n_samples * 0.3), replace=False)
    y[risk_indices] = 1
    
    # 让风险样本的某些特征值更高
    X[risk_indices, 0] += 2  # 交易金额
    X[risk_indices, 1] += 1.5  # 交易频率
    X[risk_indices, 2] += 1  # 异常登录地点
    
    feature_names = [f'feature_{i}' for i in range(n_features)]
    return X, y, feature_names


def save_strategy_analysis_data(X, y, feature_names, file_path="data/datasets/strategy_analysis_data.pkl"):
    """保存策略分析数据到文件（同时保存pkl和csv格式）
    
    Args:
        X: 特征矩阵
        y: 标签数组
        feature_names: 特征名称列表
        file_path: 保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 保存pkl格式
    data = {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "n_samples": len(X),
        "n_features": len(feature_names),
        "description": "策略分析数据，用于训练策略分析智能体"
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"策略分析数据已保存到: {file_path}")
    
    # 保存csv格式
    csv_path = file_path.replace('.pkl', '.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # 写入表头
        header = ['sample_id'] + feature_names + ['label', 'label_name']
        writer.writerow(header)
        
        # 写入数据
        for i, (features, label) in enumerate(zip(X, y)):
            label_name = '正常' if label == 0 else '风险'
            row = [i] + features.tolist() + [int(label), label_name]
            writer.writerow(row)
    
    print(f"策略分析数据已保存到: {csv_path} (CSV格式，便于阅读)")


def load_strategy_analysis_data(file_path="data/datasets/strategy_analysis_data.pkl"):
    """从文件加载策略分析数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        X: 特征矩阵
        y: 标签数组
        feature_names: 特征名称列表
    """
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"从 {file_path} 加载策略分析数据，样本数: {data['n_samples']}, 特征数: {data['n_features']}")
    return data["X"], data["y"], data["feature_names"]


if __name__ == "__main__":
    # 生成示例数据
    X, y, feature_names = generate_strategy_analysis_data(n_samples=1000)
    
    # 保存数据
    save_strategy_analysis_data(X, y, feature_names)
    
    # 加载数据
    X_loaded, y_loaded, feature_names_loaded = load_strategy_analysis_data()
    
    print(f"原始数据样本数: {len(X)}, 加载数据样本数: {len(X_loaded)}")
    print(f"原始数据特征数: {len(feature_names)}, 加载数据特征数: {len(feature_names_loaded)}")
    print(f"原始数据标签分布: {np.bincount(y.astype(int))}, 加载数据标签分布: {np.bincount(y_loaded.astype(int))}")
