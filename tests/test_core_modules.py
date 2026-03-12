import sys
import os

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel, generate_sample_data
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection, generate_sample_text_data
from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis, generate_sample_graph_data
from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent, generate_sample_strategy_data

class TestUserBehaviorModel:
    def test_initialization(self):
        model = UserBehaviorSequenceModel()
        assert model is not None
    
    def test_data_generation(self):
        X, y = generate_sample_data(n_samples=100)
        assert len(X) == 100
        assert len(y) == 100
    
    def test_training(self):
        model = UserBehaviorSequenceModel()
        X, y = generate_sample_data(n_samples=100)
        history = model.train(X, y, epochs=2, batch_size=32)
        assert history is not None
    
    def test_prediction(self):
        model = UserBehaviorSequenceModel()
        X, y = generate_sample_data(n_samples=100)
        model.train(X, y, epochs=2, batch_size=32)
        test_sequences = [[1, 2, 3, 4, 5], [100, 101, 102, 103]]
        predictions = model.predict(test_sequences)
        assert len(predictions) == 2

class TestNLPRiskDetection:
    def test_initialization(self):
        model = NLPRiskDetection()
        assert model is not None
    
    def test_data_generation(self):
        texts, labels = generate_sample_text_data(n_samples=100)
        assert len(texts) == 100
        assert len(labels) == 100
    
    def test_training(self):
        model = NLPRiskDetection()
        texts, labels = generate_sample_text_data(n_samples=100)
        history = model.train(texts, labels, epochs=2, batch_size=32)
        assert history is not None
    
    def test_prediction(self):
        model = NLPRiskDetection()
        texts, labels = generate_sample_text_data(n_samples=100)
        model.train(texts, labels, epochs=2, batch_size=32)
        test_texts = ["我想购买商品", "加微信返现"]
        predictions = model.predict(test_texts)
        assert len(predictions) == 2

class TestGraphRiskAnalysis:
    def test_initialization(self):
        graph = GraphRiskAnalysis()
        assert graph is not None
    
    def test_node_adding(self):
        graph = GraphRiskAnalysis()
        graph.add_node("user1", {"type": "normal"})
        graph.add_node("user2", {"type": "fraud"})
        nodes = graph.get_nodes()
        assert len(nodes) == 2
    
    def test_edge_adding(self):
        graph = GraphRiskAnalysis()
        graph.add_node("user1", {"type": "normal"})
        graph.add_node("user2", {"type": "fraud"})
        graph.add_edge("user1", "user2", weight=1.0)
        edges = graph.get_edges()
        assert len(edges) == 1
    
    def test_fraud_ring_detection(self):
        graph = generate_sample_graph_data()
        fraud_rings = graph.detect_fraud_ring(min_size=3)
        assert isinstance(fraud_rings, list)

class TestStrategyAnalysisAgent:
    def test_initialization(self):
        agent = StrategyAnalysisAgent()
        assert agent is not None
    
    def test_data_generation(self):
        X, y, feature_names = generate_sample_strategy_data(n_samples=100)
        assert X.shape == (100, 20)
        assert len(y) == 100
        assert len(feature_names) == 20
    
    def test_model_training(self):
        agent = StrategyAnalysisAgent()
        X, y, feature_names = generate_sample_strategy_data(n_samples=100)
        model, report = agent.train_model(X, y)
        assert model is not None
    
    def test_strategy_analysis(self):
        agent = StrategyAnalysisAgent()
        X, y, feature_names = generate_sample_strategy_data(n_samples=100)
        agent.train_model(X, y)
        analysis = agent.analyze_strategy(X, y)
        assert analysis is not None
    
    def test_key_feature_identification(self):
        agent = StrategyAnalysisAgent()
        X, y, feature_names = generate_sample_strategy_data(n_samples=100)
        agent.train_model(X, y)
        key_features = agent.identify_key_features(feature_names)
        assert key_features is not None

if __name__ == "__main__":
    # 运行所有测试
    pytest.main([__file__])