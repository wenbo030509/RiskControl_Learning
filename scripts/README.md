# 独立执行脚本说明

本目录包含了各个模型的独立执行脚本，用于训练、测试和可视化模型。

## 脚本列表

### 用户行为序列模型
- `train_user_behavior.py` - 训练用户行为序列模型
- `test_user_behavior.py` - 测试用户行为序列模型
- `visualize_user_behavior.py` - 可视化用户行为序列模型训练结果

### NLP文本风险检测模型
- `train_nlp_risk.py` - 训练NLP文本风险检测模型
- `test_nlp_risk.py` - 测试NLP文本风险检测模型
- `visualize_nlp_risk.py` - 可视化NLP文本风险检测模型训练结果

### 策略分析智能体
- `train_agent_analysis.py` - 训练策略分析智能体
- `test_agent_analysis.py` - 测试策略分析智能体

### 图风险分析模型
- `test_graph_risk.py` - 测试图风险分析模型

## 使用方法

### 训练模型
```bash
# 训练用户行为序列模型
python3 scripts/train_user_behavior.py

# 训练NLP文本风险检测模型
python3 scripts/train_nlp_risk.py

# 训练策略分析智能体
python3 scripts/train_agent_analysis.py
```

### 测试模型
```bash
# 测试用户行为序列模型
python3 scripts/test_user_behavior.py

# 测试NLP文本风险检测模型
python3 scripts/test_nlp_risk.py

# 测试策略分析智能体
python3 scripts/test_agent_analysis.py

# 测试图风险分析模型
python3 scripts/test_graph_risk.py
```

### 可视化训练结果
```bash
# 可视化用户行为序列模型训练结果
python3 scripts/visualize_user_behavior.py

# 可视化NLP文本风险检测模型训练结果
python3 scripts/visualize_nlp_risk.py
```

## 结果保存

- 训练历史和模型文件保存在 `results/training/` 目录
- 测试结果保存在 `results/test/` 目录
- 可视化结果保存在 `results/visualization/` 目录

所有文件都使用时间戳命名，确保结果的唯一性和可追溯性。
