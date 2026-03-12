from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType
import numpy as np

class MilvusConfig:
    def __init__(self, host="localhost", port="19530", collection_name="risk_control"):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.collection = None
    
    def connect(self):
        try:
            connections.connect("default", host=self.host, port=self.port)
            print("Connected to Milvus successfully")
        except Exception as e:
            print(f"Failed to connect to Milvus: {e}")
    
    def create_collection(self, dim=128):
        try:
            # 定义字段
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="user_id", dtype=DataType.VARCHAR, max_length=100),
                FieldSchema(name="feature_vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
                FieldSchema(name="risk_score", dtype=DataType.FLOAT),
                FieldSchema(name="timestamp", dtype=DataType.VARCHAR, max_length=50)
            ]
            
            # 创建 schema
            schema = CollectionSchema(fields, "Risk control feature vectors")
            
            # 创建集合
            self.collection = Collection(self.collection_name, schema)
            print(f"Created collection {self.collection_name}")
            
            # 创建索引
            index_params = {
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128},
                "metric_type": "L2"
            }
            self.collection.create_index("feature_vector", index_params)
            print("Created index on feature_vector")
            
        except Exception as e:
            print(f"Failed to create collection: {e}")
    
    def load_collection(self):
        if self.collection:
            self.collection.load()
            print("Collection loaded")
        else:
            try:
                self.collection = Collection(self.collection_name)
                self.collection.load()
                print("Collection loaded")
            except Exception as e:
                print(f"Failed to load collection: {e}")
    
    def insert_data(self, data):
        if not self.collection:
            self.load_collection()
        
        try:
            result = self.collection.insert(data)
            print(f"Inserted {len(data)} rows")
            return result
        except Exception as e:
            print(f"Failed to insert data: {e}")
            return None
    
    def search(self, query_vectors, limit=10, expr=None):
        if not self.collection:
            self.load_collection()
        
        try:
            search_params = {
                "metric_type": "L2",
                "params": {"nprobe": 10}
            }
            
            results = self.collection.search(
                data=query_vectors,
                anns_field="feature_vector",
                param=search_params,
                limit=limit,
                expr=expr
            )
            return results
        except Exception as e:
            print(f"Failed to search: {e}")
            return None
    
    def query(self, expr, output_fields=None):
        if not self.collection:
            self.load_collection()
        
        try:
            results = self.collection.query(
                expr=expr,
                output_fields=output_fields
            )
            return results
        except Exception as e:
            print(f"Failed to query: {e}")
            return None
    
    def get_collection_stats(self):
        if not self.collection:
            self.load_collection()
        
        try:
            stats = self.collection.num_entities
            print(f"Collection has {stats} entities")
            return stats
        except Exception as e:
            print(f"Failed to get collection stats: {e}")
            return None
    
    def close(self):
        try:
            connections.disconnect("default")
            print("Milvus connection closed")
        except Exception as e:
            print(f"Failed to close connection: {e}")

if __name__ == "__main__":
    # 示例使用
    milvus_config = MilvusConfig()
    milvus_config.connect()
    
    # 创建集合
    milvus_config.create_collection(dim=128)
    
    # 生成示例数据
    n_samples = 10
    data = [
        [f"user_{i}" for i in range(n_samples)],
        [np.random.rand(128).tolist() for _ in range(n_samples)],
        [np.random.random() for _ in range(n_samples)],
        ["2024-01-01" for _ in range(n_samples)]
    ]
    
    # 插入数据
    milvus_config.insert_data(data)
    
    # 搜索相似向量
    query_vector = [np.random.rand(128).tolist()]
    results = milvus_config.search(query_vector, limit=5)
    print("Search results:", results)
    
    # 查询特定用户
    query_results = milvus_config.query("user_id == 'user_0'", ["user_id", "risk_score"])
    print("Query results:", query_results)
    
    # 获取集合统计信息
    milvus_config.get_collection_stats()
    
    milvus_config.close()