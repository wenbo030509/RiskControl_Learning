import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel
from data.user_behavior_data import load_user_behavior_data
from core_ai.utils.training_utils import TrainingUtils
import numpy as np
import glob
from sklearn.metrics import confusion_matrix

if __name__ == "__main__":
    print("开始测试用户行为序列模型...")
    
    # 初始化工具类
    utils = TrainingUtils()
    
    # 找到最新的模型文件
    model_files = glob.glob('results/training/*_user_behavior_model.keras')
    if not model_files:
        print("未找到模型文件！")
        sys.exit(1)
    
    latest_model_file = max(model_files, key=os.path.getctime)
    print(f"使用最新的模型文件: {latest_model_file}")
    
    # 初始化模型并加载
    model = UserBehaviorSequenceModel()
    model.load(latest_model_file)
    
    # 加载测试数据
    X_test, y_test = load_user_behavior_data()
    X_test_padded = model.preprocess(X_test)
    
    # 预测
    predictions = model.predict(X_test_padded)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_test = np.array(y_test)
    
    # 计算准确率
    accuracy = np.mean(y_pred == y_test)
    print(f"测试准确率: {accuracy * 100:.2f}%")
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    
    # 生成实验名称
    experiment_name = utils.generate_experiment_name("user_behavior_test")
    
    # 准备测试结果
    test_results = {
        "timestamp": experiment_name.split('_')[0] + '_' + experiment_name.split('_')[1],
        "model": "user_behavior",
        "accuracy": float(accuracy),
        "test_samples": len(X_test),
        "confusion_matrix": cm.tolist(),
        "classes": ["0", "1"]
    }
    
    # 保存测试结果
    utils.save_test_results(test_results, experiment_name)
    
    # 可视化测试结果
    utils.visualize_test_results(test_results, experiment_name)
    
    print("测试完成！")
