import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

class StrategyAnalysisAgent:
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
    
    def train_model(self, X, y, model_name='random_forest'):
        # 训练风险预测模型
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        if model_name == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # 评估模型
            y_pred = model.predict(X_test)
            report = classification_report(y_test, y_pred)
            print(f"Model performance:\n{report}")
            
            # 计算特征重要性
            if hasattr(model, 'feature_importances_'):
                self.feature_importance[model_name] = model.feature_importances_
            
            self.models[model_name] = model
            return model, report
        
        return None, None
    
    def predict_risk(self, X, model_name='random_forest'):
        # 预测风险
        if model_name in self.models:
            model = self.models[model_name]
            return model.predict_proba(X)[:, 1]
        return None
    
    def analyze_strategy(self, X, y, threshold=0.5):
        # 分析策略效果
        if not self.models:
            print("No model trained yet")
            return None
        
        # 使用默认模型预测
        model_name = list(self.models.keys())[0]
        risk_scores = self.predict_risk(X, model_name)
        
        # 计算不同阈值下的效果
        results = []
        for t in np.arange(0.1, 1.0, 0.1):
            predictions = (risk_scores >= t).astype(int)
            report = classification_report(y, predictions, output_dict=True)
            # 处理当所有预测都是 0 时的情况
            if '1' in report:
                precision = report['1']['precision']
                recall = report['1']['recall']
                f1_score = report['1']['f1-score']
            else:
                precision = 0.0
                recall = 0.0
                f1_score = 0.0
            results.append({
                'threshold': t,
                'accuracy': report['accuracy'],
                'precision': precision,
                'recall': recall,
                'f1-score': f1_score
            })
        
        return pd.DataFrame(results)
    
    def identify_key_features(self, feature_names, model_name='random_forest', top_n=10):
        # 识别关键特征
        if model_name not in self.feature_importance:
            print("Feature importance not available")
            return None
        
        importances = self.feature_importance[model_name]
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return feature_importance_df.head(top_n)
    
    def generate_recommendations(self, feature_importance_df):
        # 生成策略建议
        recommendations = []
        
        for _, row in feature_importance_df.iterrows():
            feature = row['feature']
            importance = row['importance']
            
            if importance > 0.1:
                recommendations.append(f"重点监控特征: {feature} (重要性: {importance:.4f})")
            elif importance > 0.05:
                recommendations.append(f"关注特征: {feature} (重要性: {importance:.4f})")
        
        return recommendations
    
    def simulate_strategy(self, X, y, current_threshold, new_threshold):
        # 模拟策略调整效果
        model_name = list(self.models.keys())[0]
        risk_scores = self.predict_risk(X, model_name)
        
        current_predictions = (risk_scores >= current_threshold).astype(int)
        new_predictions = (risk_scores >= new_threshold).astype(int)
        
        current_report = classification_report(y, current_predictions, output_dict=True)
        new_report = classification_report(y, new_predictions, output_dict=True)
        
        # 处理当没有正例预测时的情况
        def get_metric(report, metric):
            if '1' in report:
                return report['1'][metric]
            return 0.0
        
        comparison = {
            'metric': ['accuracy', 'precision', 'recall', 'f1-score'],
            'current': [
                current_report['accuracy'],
                get_metric(current_report, 'precision'),
                get_metric(current_report, 'recall'),
                get_metric(current_report, 'f1-score')
            ],
            'new': [
                new_report['accuracy'],
                get_metric(new_report, 'precision'),
                get_metric(new_report, 'recall'),
                get_metric(new_report, 'f1-score')
            ],
            'change': [
                new_report['accuracy'] - current_report['accuracy'],
                get_metric(new_report, 'precision') - get_metric(current_report, 'precision'),
                get_metric(new_report, 'recall') - get_metric(current_report, 'recall'),
                get_metric(new_report, 'f1-score') - get_metric(current_report, 'f1-score')
            ]
        }
        
        return pd.DataFrame(comparison)

