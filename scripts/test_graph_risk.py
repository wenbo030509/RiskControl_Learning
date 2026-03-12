import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis
from data.graph_risk_data import load_graph_risk_data
from core_ai.utils.training_utils import TrainingUtils
import json

if __name__ == "__main__":
    print("开始测试图风险分析模型...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 加载测试数据
    graph = load_graph_risk_data()
    
    # 检测社区
    communities = graph.detect_communities()
    print("社区检测结果:")
    print(communities)
    
    # 检测欺诈团伙
    fraud_rings = graph.detect_fraud_ring(min_size=3)
    print("\n欺诈团伙检测结果:")
    for i, ring in enumerate(fraud_rings):
        print(f"团伙 {i+1}: {ring}")
    
    # 检测异常节点
    anomalies = graph.detect_anomalies()
    print("\n异常节点检测结果:")
    print(anomalies)
    
    # 预测可能的连接
    possible_connections = graph.predict_connections(threshold=0.3)
    print("\n可能的关联预测:")
    for conn in possible_connections[:10]:  # 只显示前10个
        print(f"{conn[0]} - {conn[1]}: 相似度 {conn[2]:.4f}")
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("graph_risk_test")
    
    # 保存测试结果
    test_result = {
        "timestamp": experiment_name.split('_')[0] + '_' + experiment_name.split('_')[1],
        "model": "graph_risk",
        "communities": communities,
        "fraud_rings": fraud_rings,
        "anomalies": anomalies,
        "possible_connections": possible_connections[:10]  # 只保存前10个
    }
    
    utils.save_test_results(test_result, experiment_name)
    
    print("测试完成！")
