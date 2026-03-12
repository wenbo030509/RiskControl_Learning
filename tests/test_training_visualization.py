import sys
import os
from sklearn.metrics import classification_report, confusion_matrix

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection
from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent
from core_ai.utils.training_utils import TrainingUtils, generate_mock_data

class TestTrainingVisualization:
    def __init__(self):
        self.utils = TrainingUtils()
    
    def test_user_behavior_model(self):
        """测试用户行为序列模型"""
        print("\n=== Testing User Behavior Model ===")
        
        # 生成mock数据
        X_train, y_train = generate_mock_data('user_behavior', n_samples=1000)
        X_test, y_test = generate_mock_data('user_behavior', n_samples=200)
        
        # 初始化模型
        model = UserBehaviorSequenceModel()
        
        # 生成实验名称
        experiment_name = self.utils.generate_experiment_name("user_behavior")
        print(f"Experiment name: {experiment_name}")
        
        # 训练模型
        print("Training model...")
        history = model.train(X_train, y_train, epochs=5, batch_size=32, validation_split=0.2)
        
        # 保存训练历史
        self.utils.save_training_history(history, experiment_name)
        
        # 可视化训练过程
        self.utils.visualize_training(history, experiment_name)
        
        # 测试模型
        print("Testing model...")
        y_pred = model.predict(X_test)
        y_pred_classes = (y_pred >= 0.5).astype(int).flatten()
        
        # 生成分类报告
        report = classification_report(y_test, y_pred_classes, output_dict=True)
        cm = confusion_matrix(y_test, y_pred_classes).tolist()
        
        # 保存测试结果
        test_results = {
            'classification_report': report,
            'confusion_matrix': cm,
            'classes': ['normal', 'risky']
        }
        self.utils.save_test_results(test_results, experiment_name)
        
        # 可视化测试结果
        self.utils.visualize_test_results(test_results, experiment_name)
        
        # 保存模型
        self.utils.save_model(model.model, experiment_name)
        
        print("User behavior model test completed!")
    
    def test_nlp_risk_model(self):
        """测试NLP文本风险识别模型"""
        print("\n=== Testing NLP Risk Detection Model ===")
        
        # 生成mock数据
        texts_train, labels_train = generate_mock_data('nlp_risk', n_samples=1000)
        texts_test, labels_test = generate_mock_data('nlp_risk', n_samples=200)
        
        # 初始化模型
        model = NLPRiskDetection()
        
        # 生成实验名称
        experiment_name = self.utils.generate_experiment_name("nlp_risk")
        print(f"Experiment name: {experiment_name}")
        
        # 训练模型
        print("Training model...")
        history = model.train(texts_train, labels_train, epochs=5, batch_size=32, validation_split=0.2)
        
        # 保存训练历史
        self.utils.save_training_history(history, experiment_name)
        
        # 可视化训练过程
        self.utils.visualize_training(history, experiment_name)
        
        # 测试模型
        print("Testing model...")
        y_pred = model.predict(texts_test)
        y_pred_classes = (y_pred >= 0.5).astype(int).flatten()
        
        # 生成分类报告
        report = classification_report(labels_test, y_pred_classes, output_dict=True)
        cm = confusion_matrix(labels_test, y_pred_classes).tolist()
        
        # 保存测试结果
        test_results = {
            'classification_report': report,
            'confusion_matrix': cm,
            'classes': ['normal', 'risky']
        }
        self.utils.save_test_results(test_results, experiment_name)
        
        # 可视化测试结果
        self.utils.visualize_test_results(test_results, experiment_name)
        
        # 保存模型
        self.utils.save_model(model.model, experiment_name)
        
        print("NLP risk detection model test completed!")
    
    def test_strategy_analysis_agent(self):
        """测试策略分析智能体"""
        print("\n=== Testing Strategy Analysis Agent ===")
        
        # 生成mock数据
        X_train, y_train, feature_names = generate_mock_data('strategy_analysis', n_samples=1000)
        X_test, y_test, _ = generate_mock_data('strategy_analysis', n_samples=200)
        
        # 初始化智能体
        agent = StrategyAnalysisAgent()
        
        # 生成实验名称
        experiment_name = self.utils.generate_experiment_name("strategy_analysis")
        print(f"Experiment name: {experiment_name}")
        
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
        
        # 保存测试结果
        test_results = {
            'model_performance': report,
            'strategy_analysis': strategy_analysis.to_dict(),
            'key_features': key_features.to_dict(),
            'recommendations': recommendations
        }
        self.utils.save_test_results(test_results, experiment_name)
        
        print("Strategy analysis agent test completed!")
    
    def run_all_tests(self):
        """运行所有测试"""
        print("Starting training visualization tests...")
        
        # 测试用户行为模型
        self.test_user_behavior_model()
        
        # 测试NLP风险检测模型
        self.test_nlp_risk_model()
        
        # 测试策略分析智能体
        self.test_strategy_analysis_agent()
        
        print("\nAll tests completed!")

if __name__ == "__main__":
    # 运行测试
    tester = TestTrainingVisualization()
    tester.run_all_tests()