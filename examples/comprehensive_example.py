import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel, generate_sample_data
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection, generate_sample_text_data
from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis, generate_sample_graph_data
from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent, generate_sample_strategy_data

class RiskControlSystem:
    def __init__(self):
        self.user_behavior_model = None
        self.nlp_model = None
        self.graph_analyzer = None
        self.strategy_agent = None
    
    def initialize_models(self):
        print("Initializing models...")
        
        # 初始化用户行为序列模型
        print("1. Initializing user behavior sequence model...")
        self.user_behavior_model = UserBehaviorSequenceModel()
        
        # 初始化NLP风险检测模型
        print("2. Initializing NLP risk detection model...")
        self.nlp_model = NLPRiskDetection()
        
        # 初始化图风险分析
        print("3. Initializing graph risk analysis...")
        self.graph_analyzer = GraphRiskAnalysis()
        
        # 初始化策略分析智能体
        print("4. Initializing strategy analysis agent...")
        self.strategy_agent = StrategyAnalysisAgent()
        
        print("Models initialized successfully!")
    
    def train_models(self):
        print("\nTraining models...")
        
        # 训练用户行为序列模型
        print("1. Training user behavior sequence model...")
        X_behavior, y_behavior = generate_sample_data()
        self.user_behavior_model.train(X_behavior, y_behavior, epochs=3, batch_size=32)
        
        # 训练NLP风险检测模型
        print("2. Training NLP risk detection model...")
        texts, labels = generate_sample_text_data()
        self.nlp_model.train(texts, labels, epochs=3, batch_size=32)
        
        # 训练策略分析智能体
        print("3. Training strategy analysis agent...")
        X_strategy, y_strategy, feature_names = generate_sample_strategy_data()
        self.strategy_agent.train_model(X_strategy, y_strategy)
        
        print("Models trained successfully!")
    
    def run_risk_analysis(self):
        print("\nRunning risk analysis...")
        
        # 1. 用户行为风险分析
        print("1. User behavior risk analysis:")
        test_sequences = [[1, 2, 3, 4, 5], [100, 101, 102, 103]]
        behavior_predictions = self.user_behavior_model.predict(test_sequences)
        print(f"Behavior risk predictions: {behavior_predictions}")
        
        # 2. 文本风险分析
        print("\n2. Text risk analysis:")
        test_texts = ["我想购买商品", "加微信返现"]
        text_predictions = self.nlp_model.predict(test_texts)
        print(f"Text risk predictions: {text_predictions}")
        
        # 3. 图风险分析
        print("\n3. Graph risk analysis:")
        graph = generate_sample_graph_data()
        fraud_rings = graph.detect_fraud_ring(min_size=3)
        print(f"Detected fraud rings: {fraud_rings}")
        
        # 4. 策略分析
        print("\n4. Strategy analysis:")
        X_strategy, y_strategy, feature_names = generate_sample_strategy_data()
        strategy_analysis = self.strategy_agent.analyze_strategy(X_strategy, y_strategy)
        print("Strategy analysis results:")
        print(strategy_analysis.head())
        
        # 5. 关键特征识别
        print("\n5. Key feature identification:")
        key_features = self.strategy_agent.identify_key_features(feature_names)
        print("Key features:")
        print(key_features)
        
        # 6. 策略建议
        print("\n6. Strategy recommendations:")
        recommendations = self.strategy_agent.generate_recommendations(key_features)
        for rec in recommendations:
            print(f"- {rec}")
    
    def run_full_demo(self):
        print("=== Risk Control System Demo ===")
        self.initialize_models()
        self.train_models()
        self.run_risk_analysis()
        print("\n=== Demo completed ===")

if __name__ == "__main__":
    # 修复导入路径问题
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 重新导入模块
    from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel, generate_sample_data
    from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection, generate_sample_text_data
    from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis, generate_sample_graph_data
    from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent, generate_sample_strategy_data
    
    class RiskControlSystem:
        def __init__(self):
            self.user_behavior_model = None
            self.nlp_model = None
            self.graph_analyzer = None
            self.strategy_agent = None
        
        def initialize_models(self):
            print("Initializing models...")
            
            # 初始化用户行为序列模型
            print("1. Initializing user behavior sequence model...")
            self.user_behavior_model = UserBehaviorSequenceModel()
            
            # 初始化NLP风险检测模型
            print("2. Initializing NLP risk detection model...")
            self.nlp_model = NLPRiskDetection()
            
            # 初始化图风险分析
            print("3. Initializing graph risk analysis...")
            self.graph_analyzer = GraphRiskAnalysis()
            
            # 初始化策略分析智能体
            print("4. Initializing strategy analysis agent...")
            self.strategy_agent = StrategyAnalysisAgent()
            
            print("Models initialized successfully!")
        
        def train_models(self):
            print("\nTraining models...")
            
            # 训练用户行为序列模型
            print("1. Training user behavior sequence model...")
            X_behavior, y_behavior = generate_sample_data()
            self.user_behavior_model.train(X_behavior, y_behavior, epochs=3, batch_size=32)
            
            # 训练NLP风险检测模型
            print("2. Training NLP risk detection model...")
            texts, labels = generate_sample_text_data()
            self.nlp_model.train(texts, labels, epochs=3, batch_size=32)
            
            # 训练策略分析智能体
            print("3. Training strategy analysis agent...")
            X_strategy, y_strategy, feature_names = generate_sample_strategy_data()
            self.strategy_agent.train_model(X_strategy, y_strategy)
            
            print("Models trained successfully!")
        
        def run_risk_analysis(self):
            print("\nRunning risk analysis...")
            
            # 1. 用户行为风险分析
            print("1. User behavior risk analysis:")
            test_sequences = [[1, 2, 3, 4, 5], [100, 101, 102, 103]]
            behavior_predictions = self.user_behavior_model.predict(test_sequences)
            print(f"Behavior risk predictions: {behavior_predictions}")
            
            # 2. 文本风险分析
            print("\n2. Text risk analysis:")
            test_texts = ["我想购买商品", "加微信返现"]
            text_predictions = self.nlp_model.predict(test_texts)
            print(f"Text risk predictions: {text_predictions}")
            
            # 3. 图风险分析
            print("\n3. Graph risk analysis:")
            graph = generate_sample_graph_data()
            fraud_rings = graph.detect_fraud_ring(min_size=3)
            print(f"Detected fraud rings: {fraud_rings}")
            
            # 4. 策略分析
            print("\n4. Strategy analysis:")
            X_strategy, y_strategy, feature_names = generate_sample_strategy_data()
            strategy_analysis = self.strategy_agent.analyze_strategy(X_strategy, y_strategy)
            print("Strategy analysis results:")
            print(strategy_analysis.head())
            
            # 5. 关键特征识别
            print("\n5. Key feature identification:")
            key_features = self.strategy_agent.identify_key_features(feature_names)
            print("Key features:")
            print(key_features)
            
            # 6. 策略建议
            print("\n6. Strategy recommendations:")
            recommendations = self.strategy_agent.generate_recommendations(key_features)
            for rec in recommendations:
                print(f"- {rec}")
        
        def run_full_demo(self):
            print("=== Risk Control System Demo ===")
            self.initialize_models()
            self.train_models()
            self.run_risk_analysis()
            print("\n=== Demo completed ===")
    
    # 运行演示
    system = RiskControlSystem()
    system.run_full_demo()