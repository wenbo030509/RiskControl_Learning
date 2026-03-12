#!/usr/bin/env python3
"""
分析pkl格式数据集的脚本

Usage:
    python3 data/analyze_pkl_data.py <dataset_path>

Example:
    python3 data/analyze_pkl_data.py data/datasets/user_behavior_data.pkl
"""

import pickle
import sys
import os
import numpy as np


def analyze_user_behavior_data(data):
    """分析用户行为数据"""
    print(f"用户行为数据分析:")
    print(f"- 样本数: {len(data['X'])}")
    print(f"- 标签分布: 正常用户: {data['y'].count(0)}, 异常用户: {data['y'].count(1)}")
    
    # 分析序列长度
    sequence_lengths = [len(seq) for seq in data['X']]
    print(f"- 序列长度统计:")
    print(f"  最小长度: {min(sequence_lengths)}")
    print(f"  最大长度: {max(sequence_lengths)}")
    print(f"  平均长度: {np.mean(sequence_lengths):.2f}")
    
    # 显示前3个样本
    print(f"\n前3个样本:")
    for i, (seq, label) in enumerate(zip(data['X'][:3], data['y'][:3])):
        print(f"样本 {i+1}: 长度={len(seq)}, 标签={'正常' if label == 0 else '异常'}")
        print(f"  序列: {seq[:10]}{'...' if len(seq) > 10 else ''}")


def analyze_nlp_risk_data(data):
    """分析NLP风险数据"""
    print(f"NLP风险数据分析:")
    print(f"- 样本数: {len(data['texts'])}")
    print(f"- 标签分布: 正常文本: {data['labels'].count(0)}, 风险文本: {data['labels'].count(1)}")
    
    # 分析文本长度
    text_lengths = [len(text) for text in data['texts']]
    print(f"- 文本长度统计:")
    print(f"  最小长度: {min(text_lengths)}")
    print(f"  最大长度: {max(text_lengths)}")
    print(f"  平均长度: {np.mean(text_lengths):.2f}")
    
    # 显示前5个样本
    print(f"\n前5个样本:")
    for i, (text, label) in enumerate(zip(data['texts'][:5], data['labels'][:5])):
        print(f"样本 {i+1}: 标签={'正常' if label == 0 else '风险'}")
        print(f"  文本: {text}")


def analyze_strategy_analysis_data(data):
    """分析策略分析数据"""
    print(f"策略分析数据分析:")
    print(f"- 样本数: {data['n_samples']}")
    print(f"- 特征数: {data['n_features']}")
    print(f"- 标签分布: 正常: {np.sum(data['y'] == 0)}, 风险: {np.sum(data['y'] == 1)}")
    
    # 分析特征值
    print(f"- 特征值统计:")
    print(f"  特征均值范围: {np.min(np.mean(data['X'], axis=0)):.4f} ~ {np.max(np.mean(data['X'], axis=0)):.4f}")
    print(f"  特征标准差范围: {np.min(np.std(data['X'], axis=0)):.4f} ~ {np.max(np.std(data['X'], axis=0)):.4f}")
    
    # 显示前3个样本
    print(f"\n前3个样本:")
    for i, (features, label) in enumerate(zip(data['X'][:3], data['y'][:3])):
        print(f"样本 {i+1}: 标签={'正常' if label == 0 else '风险'}")
        print(f"  特征: {features[:5]}...")  # 只显示前5个特征


def analyze_graph_risk_data(data):
    """分析图风险数据"""
    print(f"图风险数据分析:")
    print(f"- 节点数: {data['n_nodes']}")
    print(f"- 边数: {data['n_edges']}")
    
    # 分析节点类型
    normal_nodes = [node for node, attrs in data['nodes'] if attrs.get('type') == 'normal']
    fraud_nodes = [node for node, attrs in data['nodes'] if attrs.get('type') == 'fraud']
    print(f"- 节点类型分布: 正常用户: {len(normal_nodes)}, 欺诈用户: {len(fraud_nodes)}")
    
    # 分析边权重
    edge_weights = [attrs.get('weight', 1.0) for _, _, attrs in data['edges']]
    print(f"- 边权重统计:")
    print(f"  最小权重: {min(edge_weights)}")
    print(f"  最大权重: {max(edge_weights)}")
    print(f"  平均权重: {np.mean(edge_weights):.2f}")
    
    # 显示前5条边
    print(f"\n前5条边:")
    for i, (source, target, attrs) in enumerate(data['edges'][:5]):
        weight = attrs.get('weight', 1.0)
        print(f"边 {i+1}: {source} -> {target}, 权重: {weight}")


def analyze_pkl_data(file_path):
    """分析pkl数据文件"""
    if not os.path.exists(file_path):
        print(f"错误: 文件 {file_path} 不存在")
        return
    
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"\n=== 分析文件: {file_path} ===")
        print(f"文件大小: {os.path.getsize(file_path) / 1024:.2f} KB")
        
        # 根据文件名判断数据类型
        filename = os.path.basename(file_path)
        if 'user_behavior' in filename:
            analyze_user_behavior_data(data)
        elif 'nlp_risk' in filename:
            analyze_nlp_risk_data(data)
        elif 'strategy_analysis' in filename:
            analyze_strategy_analysis_data(data)
        elif 'graph_risk' in filename:
            analyze_graph_risk_data(data)
        else:
            print(f"未知数据类型，显示原始数据结构:")
            print(f"数据键: {list(data.keys())}")
            for key, value in data.items():
                if isinstance(value, (list, np.ndarray)):
                    print(f"{key}: 长度={len(value)}")
                else:
                    print(f"{key}: {value}")
        
    except Exception as e:
        print(f"错误: 无法分析文件 - {e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 data/analyze_pkl_data.py <dataset_path>")
        print("Example: python3 data/analyze_pkl_data.py data/datasets/user_behavior_data.pkl")
        sys.exit(1)
    
    file_path = sys.argv[1]
    analyze_pkl_data(file_path)
