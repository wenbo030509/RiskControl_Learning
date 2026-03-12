#!/usr/bin/env python3
# 生成所有数据集的脚本

"""
此脚本用于生成所有模型所需的数据集
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.user_behavior_data import generate_user_behavior_data, save_user_behavior_data
from data.nlp_risk_data import generate_nlp_risk_data, save_nlp_risk_data
from data.strategy_analysis_data import generate_strategy_analysis_data, save_strategy_analysis_data
from data.graph_risk_data import generate_graph_risk_data, save_graph_risk_data


def main():
    """生成所有数据集"""
    print("开始生成所有数据集...")
    
    # 生成用户行为数据
    print("\n=== 生成用户行为数据 ===")
    X_user, y_user = generate_user_behavior_data(n_samples=1000)
    save_user_behavior_data(X_user, y_user)
    
    # 生成NLP风险数据
    print("\n=== 生成NLP风险数据 ===")
    texts, labels = generate_nlp_risk_data(n_samples=1000)
    save_nlp_risk_data(texts, labels)
    
    # 生成策略分析数据
    print("\n=== 生成策略分析数据 ===")
    X_strategy, y_strategy, feature_names = generate_strategy_analysis_data(n_samples=1000)
    save_strategy_analysis_data(X_strategy, y_strategy, feature_names)
    
    # 生成图风险数据
    print("\n=== 生成图风险数据 ===")
    graph = generate_graph_risk_data()
    save_graph_risk_data(graph)
    
    print("\n所有数据集生成完成！")
    print("\n数据集位置:")
    print("- 用户行为数据: data/datasets/user_behavior_data.pkl")
    print("- NLP风险数据: data/datasets/nlp_risk_data.pkl")
    print("- 策略分析数据: data/datasets/strategy_analysis_data.pkl")
    print("- 图风险数据: data/datasets/graph_risk_data.pkl")


if __name__ == "__main__":
    main()
