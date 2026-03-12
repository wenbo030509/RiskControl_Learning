import faiss
import numpy as np
import pickle

class FaissConfig:
    def __init__(self, dim=128, index_type="IVF_FLAT"):
        self.dim = dim
        self.index_type = index_type
        self.index = None
        self.ids = []
        self.metadata = []
    
    def create_index(self, nlist=16):
        try:
            if self.index_type == "IVF_FLAT":
                self.index = faiss.IndexIVFFlat(
                    faiss.IndexFlatL2(self.dim),
                    self.dim,
                    nlist,
                    faiss.METRIC_L2
                )
            elif self.index_type == "HNSW":
                self.index = faiss.IndexHNSWFlat(self.dim, 16)
            elif self.index_type == "FLAT":
                self.index = faiss.IndexFlatL2(self.dim)
            else:
                raise ValueError(f"Unsupported index type: {self.index_type}")
            print(f"Created {self.index_type} index")
        except Exception as e:
            print(f"Failed to create index: {e}")
    
    def train(self, vectors):
        if not self.index:
            self.create_index()
        
        try:
            if hasattr(self.index, 'train'):
                self.index.train(vectors)
                print("Index trained successfully")
        except Exception as e:
            print(f"Failed to train index: {e}")
    
    def add_vectors(self, vectors, ids=None, metadata=None):
        if not self.index:
            self.create_index()
        
        try:
            # 确保向量是 numpy 数组
            vectors = np.array(vectors, dtype=np.float32)
            
            # 添加向量到索引
            self.index.add(vectors)
            
            # 保存 IDs 和元数据
            if ids:
                self.ids.extend(ids)
            else:
                self.ids.extend(range(len(self.ids), len(self.ids) + len(vectors)))
            
            if metadata:
                self.metadata.extend(metadata)
            
            print(f"Added {len(vectors)} vectors")
        except Exception as e:
            print(f"Failed to add vectors: {e}")
    
    def search(self, query_vectors, k=10):
        if not self.index:
            print("Index not created")
            return None
        
        try:
            query_vectors = np.array(query_vectors, dtype=np.float32)
            distances, indices = self.index.search(query_vectors, k)
            
            # 构建结果
            results = []
            for i, (dist, idx) in enumerate(zip(distances, indices)):
                result = []
                for d, i_idx in zip(dist, idx):
                    if i_idx < len(self.ids):
                        result.append({
                            "id": self.ids[i_idx],
                            "distance": d,
                            "metadata": self.metadata[i_idx] if i_idx < len(self.metadata) else None
                        })
                results.append(result)
            
            return results
        except Exception as e:
            print(f"Failed to search: {e}")
            return None
    
    def save(self, index_path, metadata_path):
        try:
            # 保存索引
            faiss.write_index(self.index, index_path)
            
            # 保存 IDs 和元数据
            with open(metadata_path, 'wb') as f:
                pickle.dump({"ids": self.ids, "metadata": self.metadata}, f)
            
            print(f"Index saved to {index_path}")
            print(f"Metadata saved to {metadata_path}")
        except Exception as e:
            print(f"Failed to save index: {e}")
    
    def load(self, index_path, metadata_path):
        try:
            # 加载索引
            self.index = faiss.read_index(index_path)
            
            # 加载 IDs 和元数据
            with open(metadata_path, 'rb') as f:
                data = pickle.load(f)
                self.ids = data.get("ids", [])
                self.metadata = data.get("metadata", [])
            
            print(f"Index loaded from {index_path}")
            print(f"Metadata loaded from {metadata_path}")
        except Exception as e:
            print(f"Failed to load index: {e}")
    
    def get_stats(self):
        if not self.index:
            print("Index not created")
            return None
        
        try:
            stats = {
                "n_vectors": self.index.ntotal,
                "dim": self.dim,
                "index_type": self.index_type
            }
            print(f"Index stats: {stats}")
            return stats
        except Exception as e:
            print(f"Failed to get stats: {e}")
            return None

if __name__ == "__main__":
    # 示例使用
    faiss_config = FaissConfig(dim=128, index_type="IVF_FLAT")
    
    # 生成示例数据
    n_samples = 100
    vectors = np.random.rand(n_samples, 128).astype(np.float32)
    ids = [f"user_{i}" for i in range(n_samples)]
    metadata = [{"risk_score": np.random.random(), "timestamp": "2024-01-01"} for _ in range(n_samples)]
    
    # 训练索引（对于 IVF_FLAT 需要）
    faiss_config.train(vectors)
    
    # 添加向量
    faiss_config.add_vectors(vectors, ids, metadata)
    
    # 搜索相似向量
    query_vector = np.random.rand(1, 128).astype(np.float32)
    results = faiss_config.search(query_vector, k=5)
    print("Search results:", results)
    
    # 获取统计信息
    faiss_config.get_stats()
    
    # 保存索引
    faiss_config.save("faiss_index.index", "metadata.pkl")
    
    # 加载索引
    new_faiss_config = FaissConfig(dim=128)
    new_faiss_config.load("faiss_index.index", "metadata.pkl")
    new_faiss_config.get_stats()