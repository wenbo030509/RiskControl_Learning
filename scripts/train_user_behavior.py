import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel
from data.user_behavior_data import load_user_behavior_data
from core_ai.utils.training_utils import TrainingUtils
import numpy as np

if __name__ == "__main__":
    print("开始训练用户行为序列模型...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 加载训练数据
    X, y = load_user_behavior_data()
    
    # 初始化模型
    model = UserBehaviorSequenceModel()
    
    # 训练模型
    history = model.train(X, y, epochs=5, batch_size=32)
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("user_behavior")
    
    # 保存训练历史
    utils.save_training_history(history, experiment_name)
    
    # 可视化训练过程
    utils.visualize_training(history, experiment_name)
    
    # 保存模型
    model_path = utils.save_model(model, experiment_name)
    
    print("训练完成！")
