import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent
from data.strategy_analysis_data import load_strategy_analysis_data
from core_ai.utils.training_utils import TrainingUtils
from sklearn.metrics import accuracy_score
import json

if __name__ == "__main__":
    print("开始测试策略分析智能体...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 加载测试数据
    X, y, feature_names = load_strategy_analysis_data()
    
    # 初始化智能体
    agent = StrategyAnalysisAgent()
    
    # 训练模型
    agent.train_model(X, y)
    
    # 预测
    risk_scores = agent.predict_risk(X)
    y_pred = (risk_scores >= 0.5).astype(int)
    
    # 计算准确率
    accuracy = accuracy_score(y, y_pred)
    print(f"测试准确率: {accuracy * 100:.2f}%")
    
    # 分析策略
    strategy_analysis = agent.analyze_strategy(X, y)
    print("\n策略分析结果:")
    print(strategy_analysis)
    
    # 模拟策略调整
    simulation = agent.simulate_strategy(X, y, 0.5, 0.6)
    print("\n策略调整模拟:")
    print(simulation)
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("strategy_analysis_test")
    
    # 保存测试结果
    test_result = {
        "timestamp": experiment_name.split('_')[0] + '_' + experiment_name.split('_')[1],
        "model": "strategy_analysis",
        "accuracy": float(accuracy),
        "test_samples": len(X)
    }
    
    utils.save_test_results(test_result, experiment_name)
    
    print("测试完成！")
