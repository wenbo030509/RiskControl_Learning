import sys
import os
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection
from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent
from core_ai.utils.training_utils import generate_mock_data

class TestModelPerformance:
    def __init__(self):
        pass
    
    def test_user_behavior_model_performance(self):
        """测试用户行为序列模型性能"""
        print("\n=== Testing User Behavior Model Performance ===")
        
        # 生成mock数据
        X_train, y_train = generate_mock_data('user_behavior', n_samples=1000)
        X_test, y_test = generate_mock_data('user_behavior', n_samples=500)
        
        # 初始化模型
        model = UserBehaviorSequenceModel()
        
        # 训练模型
        print("Training model...")
        model.train(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2)
        
        # 测试模型
        print("Testing model...")
        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred >= 0.5).astype(int).flatten()
        
        # 计算性能指标
        accuracy = accuracy_score(y_test, y_pred_classes)
        precision = precision_score(y_test, y_pred_classes, zero_division=0)
        recall = recall_score(y_test, y_pred_classes, zero_division=0)
        f1 = f1_score(y_test, y_pred_classes, zero_division=0)
        
        # 生成分类报告
        report = classification_report(y_test, y_pred_classes, zero_division=0)
        
        # 打印结果
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("\nClassification Report:")
        print(report)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report
        }
    
    def test_nlp_risk_model_performance(self):
        """测试NLP文本风险识别模型性能"""
        print("\n=== Testing NLP Risk Detection Model Performance ===")
        
        # 生成mock数据
        texts_train, labels_train = generate_mock_data('nlp_risk', n_samples=1000)
        texts_test, labels_test = generate_mock_data('nlp_risk', n_samples=500)
        
        # 初始化模型
        model = NLPRiskDetection()
        
        # 训练模型
        print("Training model...")
        model.train(texts_train, labels_train, epochs=10, batch_size=32, validation_split=0.2)
        
        # 测试模型
        print("Testing model...")
        y_pred = model.predict(texts_test)
        y_pred_classes = (y_pred >= 0.5).astype(int).flatten()
        
        # 计算性能指标
        accuracy = accuracy_score(labels_test, y_pred_classes)
        precision = precision_score(labels_test, y_pred_classes, zero_division=0)
        recall = recall_score(labels_test, y_pred_classes, zero_division=0)
        f1 = f1_score(labels_test, y_pred_classes, zero_division=0)
        
        # 生成分类报告
        report = classification_report(labels_test, y_pred_classes, zero_division=0)
        
        # 打印结果
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print("\nClassification Report:")
        print(report)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report
        }
    
    def test_strategy_analysis_agent_performance(self):
        """测试策略分析智能体性能"""
        print("\n=== Testing Strategy Analysis Agent Performance ===")
        
        # 生成mock数据
        X_train, y_train, feature_names = generate_mock_data('strategy_analysis', n_samples=1000)
        X_test, y_test, _ = generate_mock_data('strategy_analysis', n_samples=500)
        
        # 初始化智能体
        agent = StrategyAnalysisAgent()
        
        # 训练模型
        print("Training model...")
        model, report = agent.train_model(X_train, y_train)
        
        # 分析策略
        print("Analyzing strategy...")
        strategy_analysis = agent.analyze_strategy(X_test, y_test)
        
        # 识别关键特征
        print("Identifying key features...")
        key_features = agent.identify_key_features(feature_names)
        
        # 生成策略建议
        print("Generating recommendations...")
        recommendations = agent.generate_recommendations(key_features)
        
        # 打印结果
        print("\nModel Performance:")
        print(report)
        
        print("\nKey Features:")
        print(key_features)
        
        print("\nRecommendations:")
        for rec in recommendations:
            print(f"- {rec}")
        
        return {
            'model_performance': report,
            'key_features': key_features.to_dict(),
            'recommendations': recommendations
        }
    
    def run_all_performance_tests(self):
        """运行所有性能测试"""
        print("Starting model performance tests...")
        
        # 测试用户行为模型
        user_behavior_results = self.test_user_behavior_model_performance()
        
        # 测试NLP风险检测模型
        nlp_risk_results = self.test_nlp_risk_model_performance()
        
        # 测试策略分析智能体
        strategy_analysis_results = self.test_strategy_analysis_agent_performance()
        
        print("\nAll performance tests completed!")
        
        return {
            'user_behavior': user_behavior_results,
            'nlp_risk': nlp_risk_results,
            'strategy_analysis': strategy_analysis_results
        }

if __name__ == "__main__":
    # 运行性能测试
    tester = TestModelPerformance()
    results = tester.run_all_performance_tests()
    
    # 保存结果
    import json
    import datetime
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"results/test/{timestamp}_performance_results.json"
    
    # 确保目录存在
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    
    # 保存结果
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nPerformance results saved to {results_path}")