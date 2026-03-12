# 风控 AI 学习与项目实践

## 项目简介

本项目是一个完整的风控 AI 学习与实践框架，包含从基础思维到核心技术的全面实现。项目涵盖了风控体系搭建、AI 技术应用、工程工具集成等多个方面，旨在为风控从业者提供一个系统化的学习和实践平台。

## 项目结构

```
RiskControl/
├── basic-thinking/          # 基础思维与体系搭建
│   ├── data-system/         # 数据体系搭建
│   ├── architecture/        # 整体架构思维
│   └── response-mechanism/  # 风险响应机制
├── core_ai/                 # 核心 AI 风控技术
│   ├── user_behavior/       # 用户行为序列建模
│   ├── nlp_risk/            # NLP 文本风险识别
│   ├── graph_algorithm/     # 图算法与关系风控
│   ├── agent_analysis/      # AI 智能体辅助策略分析
│   └── utils/               # 工具函数
├── data/                   # 数据生成和管理
│   ├── datasets/           # 生成的数据集（pkl和csv格式）
│   ├── user_behavior_data.py    # 用户行为数据生成
│   ├── nlp_risk_data.py       # NLP风险数据生成
│   ├── strategy_analysis_data.py  # 策略分析数据生成
│   ├── graph_risk_data.py     # 图风险数据生成
│   ├── generate_all_datasets.py  # 批量生成数据集
│   └── analyze_pkl_data.py      # 数据集分析工具
├── engineering/             # 工程与存储工具（预留接口，暂未集成）
│   ├── neo4j/               # Neo4j 图数据库配置
│   ├── hugegraph/           # HugeGraph 图数据库配置
│   ├── milvus/              # Milvus 向量数据库配置
│   └── faiss/               # FAISS 向量数据库配置
├── examples/                # 示例代码
├── scripts/                 # 独立执行脚本
├── tests/                   # 测试文件
├── results/                 # 结果存储目录
│   ├── training/            # 训练结果和模型
│   ├── visualization/       # 训练可视化图表
│   └── test/               # 测试结果
└── README.md                # 项目说明
```

## 核心功能

### 1. 基础思维与体系搭建
- **数据体系**：从 0 到 1 搭建风控数据体系
- **架构思维**：风控整体架构设计与演进
- **响应机制**：风险快速响应流程与最佳实践

### 2. 核心 AI 风控技术
- **用户行为序列建模**：使用 LSTM 等深度学习模型分析用户行为
- **NLP 文本风险识别**：使用双向 LSTM 识别文本中的风险内容
- **图算法与关系风控**：使用 NetworkX 检测团伙欺诈和关联风险
- **AI 智能体辅助策略分析**：使用随机森林等模型进行策略优化

### 3. 工程与存储工具
- **图数据库**：Neo4j 和 HugeGraph 配置与使用（预留接口，暂未集成）
- **向量数据库**：Milvus 和 FAISS 配置与使用（预留接口，暂未集成）

## 环境要求

- Python 3.7+
- TensorFlow 2.0+
- NetworkX
- scikit-learn
- pandas
- numpy
- python-louvain (用于图社区检测)
- Neo4j Python Driver (预留接口，暂未集成)
- HugeGraph Python Driver (预留接口，暂未集成)
- PyMilvus (预留接口，暂未集成)
- FAISS (预留接口，暂未集成)

## 安装步骤

1. 克隆项目
```bash
git clone <repository-url>
cd RiskControl
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

3. 安装可选依赖
```bash
# 图数据库依赖（预留接口）
pip install neo4j-driver hugegraph-python python-louvain

# 向量数据库依赖（预留接口）
pip install pymilvus faiss-cpu
```

## 使用方法

### 1. 生成数据集

本项目采用数据分离的设计，数据生成与模型训练完全分离。首先需要生成数据集：

```bash
# 生成所有数据集（推荐）
python3 data/generate_all_datasets.py
```

生成的数据集会同时保存为两种格式：
- **pkl格式**：用于代码调用，保持Python对象完整性
- **csv格式**：用于人工查看和分析，便于用Excel等工具打开

数据集位置：
- `data/datasets/user_behavior_data.pkl` / `user_behavior_data.csv`
- `data/datasets/nlp_risk_data.pkl` / `nlp_risk_data.csv`
- `data/datasets/strategy_analysis_data.pkl` / `strategy_analysis_data.csv`
- `data/datasets/graph_risk_data.pkl` / `graph_risk_data_nodes.csv` / `graph_risk_data_edges.csv`

### 2. 查看数据集

可以使用提供的分析工具查看数据集内容：

```bash
# 查看用户行为数据
python3 data/analyze_pkl_data.py data/datasets/user_behavior_data.pkl

# 查看NLP风险数据
python3 data/analyze_pkl_data.py data/datasets/nlp_risk_data.pkl

# 查看策略分析数据
python3 data/analyze_pkl_data.py data/datasets/strategy_analysis_data.pkl

# 查看图风险数据
python3 data/analyze_pkl_data.py data/datasets/graph_risk_data.pkl
```

也可以直接用文本编辑器或Excel打开CSV文件查看数据。

### 3. 运行综合示例

```bash
python examples/comprehensive_example.py
```

### 4. 运行数据库集成示例

```bash
python examples/database_integration.py
```

### 5. 运行测试

```bash
python -m pytest tests/test_core_modules.py -v
```

### 6. 使用独立执行脚本

本项目提供了一系列独立执行脚本，位于 `scripts/` 目录，用于训练、测试和可视化各个模型。

#### 4.1 训练模型

```bash
# 训练用户行为序列模型
python3 scripts/train_user_behavior.py

# 训练NLP文本风险检测模型
python3 scripts/train_nlp_risk.py

# 训练策略分析智能体
python3 scripts/train_agent_analysis.py
```

#### 4.2 测试模型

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

#### 4.3 可视化训练结果

```bash
# 可视化用户行为序列模型训练结果
python3 scripts/visualize_user_behavior.py

# 可视化NLP文本风险检测模型训练结果
python3 scripts/visualize_nlp_risk.py
```

### 模块使用示例

#### 1. 用户行为序列建模

```python
from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel
from data.user_behavior_data import load_user_behavior_data

# 加载数据
X, y = load_user_behavior_data()

# 初始化模型
model = UserBehaviorSequenceModel()

# 训练模型
model.train(X, y, epochs=5, batch_size=32)

# 预测
test_sequences = [[1, 2, 3, 4, 5], [100, 101, 102, 103]]
predictions = model.predict(test_sequences)
print(predictions)
```

#### 2. NLP 文本风险识别

```python
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection
from data.nlp_risk_data import load_nlp_risk_data

# 加载数据
texts, labels = load_nlp_risk_data()

# 初始化模型
model = NLPRiskDetection()

# 训练模型
model.train(texts, labels, epochs=5, batch_size=32)

# 预测
test_texts = ["我想购买商品", "加微信返现"]
predictions = model.predict(test_texts)
print(predictions)
```

#### 3. 图算法与关系风控

```python
from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis
from data.graph_risk_data import load_graph_risk_data

# 加载数据
graph = load_graph_risk_data()

# 检测欺诈团伙
fraud_rings = graph.detect_fraud_ring(min_size=3)
print(fraud_rings)

# 检测异常节点
anomalies = graph.detect_anomalies()
print(anomalies)
```

#### 4. AI 智能体辅助策略分析

```python
from core_ai.agent_analysis.ai_agent import StrategyAnalysisAgent
from data.strategy_analysis_data import load_strategy_analysis_data

# 加载数据
X, y, feature_names = load_strategy_analysis_data()

# 初始化智能体
agent = StrategyAnalysisAgent()

# 训练模型
agent.train_model(X, y)

# 分析策略
strategy_analysis = agent.analyze_strategy(X, y)
print(strategy_analysis)

# 识别关键特征
key_features = agent.identify_key_features(feature_names)
print(key_features)

# 生成策略建议
recommendations = agent.generate_recommendations(key_features)
print(recommendations)
```

## 数据格式说明

### 数据集格式

本项目所有数据集都同时保存为pkl和csv两种格式：

#### pkl格式（用于代码调用）
- 优点：保持Python对象的完整性和类型信息
- 用途：训练和测试脚本直接加载使用
- 加载方式：使用各数据模块的load_xxx_data()函数

#### csv格式（用于人工查看）
- 优点：可读性强，可用Excel等工具打开
- 用途：数据分析、可视化、人工检查
- 查看方式：直接用文本编辑器或Excel打开

### 各数据集的CSV格式

#### 用户行为数据（user_behavior_data.csv）
- `sample_id`: 样本ID
- `sequence`: 用户行为序列（用|分隔）
- `sequence_length`: 序列长度
- `label`: 标签（0=正常，1=异常）
- `label_name`: 标签名称（正常/异常）

#### NLP风险数据（nlp_risk_data.csv）
- `sample_id`: 样本ID
- `text`: 文本内容
- `text_length`: 文本长度
- `label`: 标签（0=正常，1=风险）
- `label_name`: 标签名称（正常/风险）

#### 策略分析数据（strategy_analysis_data.csv）
- `sample_id`: 样本ID
- `feature_0` ~ `feature_19`: 20个特征
- `label`: 标签（0=正常，1=风险）
- `label_name`: 标签名称（正常/风险）

#### 图风险数据
- **graph_risk_data_nodes.csv**: 节点信息
  - `node_id`: 节点ID
  - `type`: 节点类型（normal/fraud）
- **graph_risk_data_edges.csv**: 边信息
  - `source`: 源节点
  - `target`: 目标节点
  - `weight`: 边权重

## 项目特点

1. **全面性**：涵盖风控从理论到实践的各个方面
2. **模块化**：各模块独立封装，易于集成和扩展
3. **实用性**：提供完整的示例和测试
4. **先进性**：使用最新的 AI 技术和工程工具
5. **可扩展性**：支持自定义模型和算法
6. **独立性**：提供独立执行脚本，方便单独运行各个模块
7. **可视化**：内置训练结果可视化功能，便于分析模型性能
8. **可追溯性**：所有结果使用时间戳命名，确保可追溯性
9. **数据分离**：数据生成与模型训练完全分离，提高代码可维护性
10. **双格式支持**：数据集同时保存为pkl和csv格式，满足不同使用场景
11. **预留接口**：包含图数据库和向量数据库的预留接口，便于未来扩展

## 适用人群

- 风控从业者
- AI 算法工程师
- 数据科学家
- 金融科技开发者
- 在校学生和研究人员

## 未来规划

1. 增加更多 AI 模型和算法
2. 提供更丰富的数据集和示例
3. 集成更多工程工具和平台（包括 Neo4j、HugeGraph、Milvus、FAISS 的实际集成）
4. 开发 Web 界面和可视化工具
5. 提供更多行业特定的风控解决方案

## 贡献指南

欢迎提交 Issue 和 Pull Request，共同完善这个项目。

## 许可证

本项目采用 MIT 许可证。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 邮箱：[wenbo030509@gmail.com]
