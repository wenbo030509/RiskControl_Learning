import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.utils.training_utils import plot_training_history, plot_confusion_matrix
import json
import glob

if __name__ == "__main__":
    print("开始可视化用户行为序列模型训练结果...")
    
    # 找到最新的训练历史文件
    history_files = glob.glob('results/training/*_user_behavior_history.json')
    if not history_files:
        print("未找到训练历史文件！")
        sys.exit(1)
    
    latest_history_file = max(history_files, key=os.path.getctime)
    print(f"使用最新的训练历史文件: {latest_history_file}")
    
    # 加载训练历史
    with open(latest_history_file, 'r') as f:
        history = json.load(f)
    
    # 生成训练历史图
    plot_training_history(history, "user_behavior")
    print("训练历史可视化完成！")
