import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

class TrainingUtils:
    def __init__(self, results_dir="results"):
        self.results_dir = results_dir
        self.training_dir = os.path.join(results_dir, "training")
        self.visualization_dir = os.path.join(results_dir, "visualization")
        self.test_dir = os.path.join(results_dir, "test")
        
        # 确保目录存在
        os.makedirs(self.training_dir, exist_ok=True)
        os.makedirs(self.visualization_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)
    
    def generate_experiment_name(self, model_name):
        """生成实验名称，包含时间戳和模型名称"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}_{model_name}"
    
    def save_training_history(self, history, experiment_name):
        """保存训练历史"""
        history_path = os.path.join(self.training_dir, f"{experiment_name}_history.json")
        
        # 转换history为可保存的格式
        history_dict = {}
        for key, values in history.history.items():
            history_dict[key] = values
        
        # 保存为JSON
        import json
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=2)
        
        print(f"Training history saved to {history_path}")
        return history_path
    
    def visualize_training(self, history, experiment_name):
        """可视化训练过程"""
        # 创建准确率和损失图
        plt.figure(figsize=(12, 6))
        
        # 准确率图
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in history.history:
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # 损失图
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        if 'val_loss' in history.history:
            plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # 保存图表
        plot_path = os.path.join(self.visualization_dir, f"{experiment_name}_training.png")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        
        print(f"Training visualization saved to {plot_path}")
        return plot_path
    
    def save_test_results(self, test_results, experiment_name):
        """保存测试结果"""
        test_path = os.path.join(self.test_dir, f"{experiment_name}_test.json")
        
        import json
        with open(test_path, 'w') as f:
            json.dump(test_results, f, indent=2)
        
        print(f"Test results saved to {test_path}")
        return test_path
    
    def visualize_test_results(self, test_results, experiment_name):
        """可视化测试结果"""
        if 'classification_report' in test_results:
            # 创建混淆矩阵可视化
            if 'confusion_matrix' in test_results:
                cm = np.array(test_results['confusion_matrix'])
                plt.figure(figsize=(8, 6))
                plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                plt.title('Confusion Matrix')
                plt.colorbar()
                
                # 添加标签
                classes = test_results.get('classes', ['0', '1'])
                tick_marks = np.arange(len(classes))
                plt.xticks(tick_marks, classes)
                plt.yticks(tick_marks, classes)
                
                # 添加数值
                thresh = cm.max() / 2.
                for i, j in np.ndindex(cm.shape):
                    plt.text(j, i, format(cm[i, j], 'd'),
                             horizontalalignment="center",
                             color="white" if cm[i, j] > thresh else "black")
                
                plt.tight_layout()
                plt.ylabel('True label')
                plt.xlabel('Predicted label')
                
                plot_path = os.path.join(self.visualization_dir, f"{experiment_name}_confusion_matrix.png")
                plt.savefig(plot_path)
                plt.close()
                print(f"Confusion matrix saved to {plot_path}")
    
    def save_model(self, model, experiment_name):
        """保存模型"""
        model_path = os.path.join(self.training_dir, f"{experiment_name}_model.keras")
        model.save(model_path)
        print(f"Model saved to {model_path}")
        return model_path

def generate_mock_data(model_type, n_samples=1000):
    """生成mock数据用于测试模型"""
    if model_type == 'user_behavior':
        # 生成用户行为序列数据
        X = []
        y = []
        
        for _ in range(n_samples):
            # 正常用户行为序列
            if np.random.random() > 0.3:
                sequence = [np.random.randint(1, 100) for _ in range(np.random.randint(10, 50))]
                y.append(0)  # 正常
            else:
                # 异常用户行为序列
                sequence = [np.random.randint(100, 200) for _ in range(np.random.randint(5, 20))]
                y.append(1)  # 异常
            X.append(sequence)
        
        return X, y
    
    elif model_type == 'nlp_risk':
        # 生成文本风险数据
        normal_texts = [
            "我想购买一件商品",
            "请问什么时候发货",
            "这个产品质量怎么样",
            "能给我优惠吗",
            "物流速度快吗"
        ]
        
        risky_texts = [
            "加微信发红包",
            "刷单返现",
            "兼职日赚 hundreds",
            "低价购买会员",
            "账号密码共享"
        ]
        
        texts = []
        labels = []
        
        for _ in range(n_samples):
            if np.random.random() > 0.3:
                # 正常文本
                text = np.random.choice(normal_texts)
                labels.append(0)
            else:
                # 风险文本
                text = np.random.choice(risky_texts)
                labels.append(1)
            texts.append(text)
        
        return texts, labels
    
    elif model_type == 'strategy_analysis':
        # 生成策略分析数据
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
    
    elif model_type == 'graph_risk':
        # 生成图风险数据
        from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis
        
        graph = GraphRiskAnalysis()
        
        # 添加正常用户
        for i in range(1, 21):
            graph.add_node(f'user_{i}', {"type": "normal"})
        
        # 添加欺诈用户
        for i in range(21, 31):
            graph.add_node(f'user_{i}', {"type": "fraud"})
        
        # 添加正常用户之间的边
        for i in range(1, 21):
            for j in range(i + 1, min(i + 4, 21)):
                graph.add_edge(f'user_{i}', f'user_{j}', weight=1.0)
        
        # 添加欺诈用户之间的紧密连接（形成团伙）
        for i in range(21, 31):
            for j in range(21, 31):
                if i != j:
                    graph.add_edge(f'user_{i}', f'user_{j}', weight=2.0)
        
        # 添加欺诈用户与正常用户的连接
        for i in range(21, 26):
            graph.add_edge(f'user_{i}', f'user_{i - 20}', weight=0.5)
        
        return graph
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")

if __name__ == "__main__":
    # 测试工具类
    utils = TrainingUtils()
    
    # 测试生成实验名称
    experiment_name = utils.generate_experiment_name("test_model")
    print(f"Generated experiment name: {experiment_name}")
    
    # 测试生成mock数据
    print("\nGenerating mock data for user behavior model...")
    X, y = generate_mock_data('user_behavior', n_samples=100)
    print(f"Generated {len(X)} samples for user behavior model")
    
    print("\nGenerating mock data for NLP risk model...")
    texts, labels = generate_mock_data('nlp_risk', n_samples=100)
    print(f"Generated {len(texts)} samples for NLP risk model")
    
    print("\nGenerating mock data for strategy analysis model...")
    X_strategy, y_strategy, feature_names = generate_mock_data('strategy_analysis', n_samples=100)
    print(f"Generated {len(X_strategy)} samples for strategy analysis model")
    
    print("\nGenerating mock data for graph risk model...")
    graph = generate_mock_data('graph_risk')
    nodes = graph.get_nodes()
    edges = graph.get_edges()
    print(f"Generated graph with {len(nodes)} nodes and {len(edges)} edges")