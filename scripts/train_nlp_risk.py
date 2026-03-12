import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection
from data.nlp_risk_data import load_nlp_risk_data
from core_ai.utils.training_utils import TrainingUtils
import time

if __name__ == "__main__":
    print("开始训练NLP文本风险检测模型...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 加载训练数据
    texts, labels = load_nlp_risk_data()
    
    # 初始化模型
    model = NLPRiskDetection()
    
    # 训练模型
    history = model.train(texts, labels, epochs=5, batch_size=32)
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("nlp_risk")
    
    # 保存训练历史
    utils.save_training_history(history, experiment_name)
    
    # 可视化训练过程
    utils.visualize_training(history, experiment_name)
    
    # 保存模型
    model_save_path = f"results/training/{experiment_name}_model.keras"
    tokenizer_save_path = f"results/training/{experiment_name}_tokenizer.pkl"
    model.save(model_save_path, tokenizer_save_path)
    print(f"模型已保存到: {model_save_path}")
    print(f"Tokenizer已保存到: {tokenizer_save_path}")
    
    print("训练完成！")
