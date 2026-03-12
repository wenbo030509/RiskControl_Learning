import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent
from data.strategy_analysis_data import load_strategy_analysis_data
from core_ai.utils.training_utils import TrainingUtils
import json

if __name__ == "__main__":
    print("开始训练策略分析智能体...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 加载训练数据
    X, y, feature_names = load_strategy_analysis_data()
    
    # 初始化智能体
    agent = StrategyAnalysisAgent()
    
    # 训练模型
    model, report = agent.train_model(X, y)
    
    # 分析策略
    strategy_analysis = agent.analyze_strategy(X, y)
    print("策略分析结果:")
    print(strategy_analysis)
    
    # 识别关键特征
    key_features = agent.identify_key_features(feature_names)
    print("\n关键特征:")
    print(key_features)
    
    # 生成建议
    recommendations = agent.generate_recommendations(key_features)
    print("\n策略建议:")
    for rec in recommendations:
        print(f"- {rec}")
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("strategy_analysis")
    
    # 保存训练结果
    training_result = {
        "timestamp": experiment_name.split('_')[0] + '_' + experiment_name.split('_')[1],
        "model": "strategy_analysis",
        "report": report,
        "key_features": key_features.to_dict('records') if key_features is not None else [],
        "recommendations": recommendations
    }
    
    os.makedirs('results/training', exist_ok=True)
    with open(f'results/training/{experiment_name}_history.json', 'w') as f:
        json.dump(training_result, f, indent=2)
    
    print("训练完成！")
