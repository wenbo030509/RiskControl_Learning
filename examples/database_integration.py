#!/usr/bin/env python3
# 数据库集成示例

"""
此示例展示如何集成Neo4j、HugeGraph、Milvus和FAISS到风控项目中

注意：运行此示例需要确保相应的数据库服务已启动：
- Neo4j: 默认连接到 localhost:7687
- HugeGraph: 默认连接到 localhost:8080
- Milvus: 默认连接到 localhost:19530
- FAISS: 本地库，无需服务
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis, generate_sample_graph_data
from core_ai.user_behavior.user_behavior_model import UserBehaviorSequenceModel, generate_sample_data
from core_ai.nlp_risk.nlp_risk_detection import NLPRiskDetection, generate_sample_text_data

# 尝试导入数据库适配器
# 注意：这些是预留接口，实际使用需要安装相应的依赖
try:
    from engineering.neo4j.neo4j_config import Neo4jConfig
except ImportError:
    print("Neo4j依赖未安装，请运行: pip install neo4j-driver")
    Neo4jConfig = None

try:
    from engineering.hugegraph.hugegraph_config import HugeGraphConfig
except ImportError as e:
    print(f"HugeGraph导入失败: {e}")
    print("HugeGraph依赖未安装或导入路径错误，请运行: pip install hugegraph-python")
    HugeGraphConfig = None

try:
    from engineering.milvus.milvus_config import MilvusConfig
except ImportError:
    print("Milvus依赖未安装，请运行: pip install pymilvus")
    MilvusConfig = None

try:
    from engineering.faiss.faiss_config import FaissConfig
except ImportError:
    print("FAISS依赖未安装，请运行: pip install faiss-cpu")
    FaissConfig = None


def neo4j_integration_example():
    """Neo4j图数据库集成示例"""
    if Neo4jConfig is None:
        print("Neo4j依赖未安装，跳过Neo4j示例")
        return
    
    print("\n=== Neo4j集成示例 ===")
    
    # 初始化Neo4j配置
    neo4j_config = Neo4jConfig()
    
    try:
        # 连接到Neo4j
        neo4j_config.connect()
        
        # 创建示例节点
        print("创建示例节点...")
        neo4j_config.create_user_node("user1", "normal")
        neo4j_config.create_user_node("user2", "normal")
        neo4j_config.create_user_node("user3", "fraud")
        
        # 创建示例边
        print("创建示例边...")
        neo4j_config.create_transaction_edge("user1", "user2", 100, "2026-03-12")
        neo4j_config.create_transaction_edge("user2", "user3", 200, "2026-03-12")
        neo4j_config.create_transaction_edge("user3", "user1", 50, "2026-03-12")
        
        # 查询用户统计
        print("查询用户统计...")
        stats = neo4j_config.get_user_stats()
        print("用户统计:", stats)
        
        # 查找欺诈团伙
        print("查找欺诈团伙...")
        fraud_rings = neo4j_config.find_fraud_rings()
        print("欺诈团伙:", fraud_rings)
        
    except Exception as e:
        print(f"Neo4j示例执行出错: {e}")
    finally:
        # 关闭连接
        neo4j_config.close()


def hugegraph_integration_example():
    """HugeGraph图数据库集成示例"""
    if HugeGraphConfig is None:
        print("HugeGraph依赖未安装，跳过HugeGraph示例")
        return
    
    print("\n=== HugeGraph集成示例 ===")
    
    # 初始化HugeGraph配置
    hugegraph_config = HugeGraphConfig()
    
    try:
        # 连接到HugeGraph
        hugegraph_config.connect()
        
        # 创建示例顶点
        print("创建示例顶点...")
        user1 = hugegraph_config.add_vertex("user", {
            "id": "user1",
            "type": "normal",
            "name": "User 1"
        })
        
        user2 = hugegraph_config.add_vertex("user", {
            "id": "user2",
            "type": "normal",
            "name": "User 2"
        })
        
        user3 = hugegraph_config.add_vertex("user", {
            "id": "user3",
            "type": "fraud",
            "name": "User 3"
        })
        
        # 创建示例边
        print("创建示例边...")
        hugegraph_config.add_edge("transaction", user1, user2, {
            "amount": 100,
            "timestamp": "2026-03-12"
        })
        
        hugegraph_config.add_edge("transaction", user2, user3, {
            "amount": 200,
            "timestamp": "2026-03-12"
        })
        
        # 查询用户统计
        print("查询用户统计...")
        stats = hugegraph_config.get_user_stats()
        print("用户统计:", stats)
        
        # 查找欺诈团伙
        print("查找欺诈团伙...")
        fraud_rings = hugegraph_config.find_fraud_rings()
        print("欺诈团伙:", fraud_rings)
        
    except Exception as e:
        print(f"HugeGraph示例执行出错: {e}")
    finally:
        # 关闭连接
        hugegraph_config.close()


def milvus_integration_example():
    """Milvus向量数据库集成示例"""
    if MilvusConfig is None:
        print("Milvus依赖未安装，跳过Milvus示例")
        return
    
    print("\n=== Milvus集成示例 ===")
    
    # 初始化Milvus配置
    milvus_config = MilvusConfig()
    
    try:
        # 连接到Milvus
        milvus_config.connect()
        
        # 创建集合
        print("创建集合...")
        milvus_config.create_collection(dim=128)
        
        # 生成示例数据
        print("生成示例数据...")
        n_samples = 10
        import numpy as np
        data = [
            [f"user_{i}" for i in range(n_samples)],
            [np.random.rand(128).tolist() for _ in range(n_samples)],
            [np.random.random() for _ in range(n_samples)],
            ["2026-03-12" for _ in range(n_samples)]
        ]
        
        # 插入数据
        print("插入数据...")
        milvus_config.insert_data(data)
        
        # 搜索相似向量
        print("搜索相似向量...")
        query_vector = [np.random.rand(128).tolist()]
        results = milvus_config.search(query_vector, limit=5)
        print("搜索结果:", results)
        
        # 查询特定用户
        print("查询特定用户...")
        query_results = milvus_config.query("user_id == 'user_0'", ["user_id", "risk_score"])
        print("查询结果:", query_results)
        
        # 获取集合统计信息
        print("获取集合统计信息...")
        milvus_config.get_collection_stats()
        
    except Exception as e:
        print(f"Milvus示例执行出错: {e}")
    finally:
        # 关闭连接
        milvus_config.close()


def faiss_integration_example():
    """FAISS向量数据库集成示例"""
    if FaissConfig is None:
        print("FAISS依赖未安装，跳过FAISS示例")
        return
    
    print("\n=== FAISS集成示例 ===")
    
    # 初始化FAISS配置
    faiss_config = FaissConfig(dim=128, index_type="IVF_FLAT")
    
    try:
        # 生成示例数据
        print("生成示例数据...")
        import numpy as np
        n_samples = 100
        vectors = np.random.rand(n_samples, 128).astype(np.float32)
        ids = [f"user_{i}" for i in range(n_samples)]
        metadata = [{"risk_score": np.random.random(), "timestamp": "2026-03-12"} for _ in range(n_samples)]
        
        # 训练索引（对于 IVF_FLAT 需要）
        print("训练索引...")
        faiss_config.train(vectors)
        
        # 添加向量
        print("添加向量...")
        faiss_config.add_vectors(vectors, ids, metadata)
        
        # 搜索相似向量
        print("搜索相似向量...")
        query_vector = np.random.rand(1, 128).astype(np.float32)
        results = faiss_config.search(query_vector, k=5)
        print("搜索结果:", results)
        
        # 获取统计信息
        print("获取统计信息...")
        faiss_config.get_stats()
        
        # 保存索引
        print("保存索引...")
        faiss_config.save("faiss_index.index", "metadata.pkl")
        
        # 加载索引
        print("加载索引...")
        new_faiss_config = FaissConfig(dim=128)
        new_faiss_config.load("faiss_index.index", "metadata.pkl")
        new_faiss_config.get_stats()
        
    except Exception as e:
        print(f"FAISS示例执行出错: {e}")


def main():
    """主函数"""
    print("风控项目数据库集成示例")
    print("=" * 60)
    
    # 运行Neo4j示例
    neo4j_integration_example()
    
    # 运行HugeGraph示例
    hugegraph_integration_example()
    
    # 运行Milvus示例
    milvus_integration_example()
    
    # 运行FAISS示例
    faiss_integration_example()
    
    print("\n" + "=" * 60)
    print("示例执行完成")


if __name__ == "__main__":
    main()
