from pyhugegraph.client import PyHugeClient

class HugeGraphConfig:
    def __init__(self, host="localhost", port=8080, graph_name="risk_control"):
        self.host = host
        self.port = port
        self.graph_name = graph_name
        self.client = None
    
    def connect(self):
        try:
            self.client = PyHugeClient(
                ip=self.host,
                port=str(self.port),
                graph=self.graph_name,
                user="",  # 默认用户名
                pwd=""  # 默认密码
            )
            print("Connected to HugeGraph successfully")
        except Exception as e:
            print(f"Failed to connect to HugeGraph: {e}")
    
    def close(self):
        if self.client:
            # PyHugeClient没有close方法
            print("HugeGraph connection closed")
    
    def add_vertex(self, label, properties):
        if not self.client:
            print("Not connected to HugeGraph")
            return None
        
        try:
            vertex = self.client.graph().add_vertex(label, properties)
            return vertex
        except Exception as e:
            print(f"Failed to add vertex: {e}")
            return None
    
    def add_edge(self, label, source, target, properties=None):
        if not self.client:
            print("Not connected to HugeGraph")
            return None
        
        try:
            edge = self.client.graph().add_edge(label, source, target, properties)
            return edge
        except Exception as e:
            print(f"Failed to add edge: {e}")
            return None
    
    def query_vertices(self, label, conditions=None, limit=100):
        if not self.client:
            print("Not connected to HugeGraph")
            return None
        
        try:
            vertices = self.client.graph().get_vertices(label, limit, conditions)
            return vertices
        except Exception as e:
            print(f"Failed to query vertices: {e}")
            return None
    
    def query_edges(self, label, conditions=None, limit=100):
        if not self.client:
            print("Not connected to HugeGraph")
            return None
        
        try:
            edges = self.client.graph().get_edges(label, limit, conditions)
            return edges
        except Exception as e:
            print(f"Failed to query edges: {e}")
            return None
    
    def execute_gremlin(self, script):
        if not self.client:
            print("Not connected to HugeGraph")
            return None
        
        try:
            # 检查GremlinManager的正确方法名
            gremlin_manager = self.client.gremlin()
            if hasattr(gremlin_manager, 'exec'):
                result = gremlin_manager.exec(script)
            elif hasattr(gremlin_manager, 'execute'):
                result = gremlin_manager.execute(script)
            elif hasattr(gremlin_manager, 'run'):
                result = gremlin_manager.run(script)
            else:
                print(f"GremlinManager has no exec, execute or run method. Available methods: {dir(gremlin_manager)}")
                return None
            return result
        except Exception as e:
            print(f"Failed to execute Gremlin script: {e}")
            return None
    
    def find_fraud_rings(self, min_size=3):
        # 使用 Gremlin 查询查找欺诈团伙
        script = f"""
        g.V().has('type', 'fraud').as('fraudster')
          .bothE()
          .otherV()
          .has('type', 'fraud')
          .groupCount().by('id')
          .toList()
        """
        return self.execute_gremlin(script)
    
    def get_user_stats(self):
        script = """
        g.V().groupCount().by('type').toList()
        """
        return self.execute_gremlin(script)

if __name__ == "__main__":
    # 示例使用
    hugegraph_config = HugeGraphConfig()
    hugegraph_config.connect()
    
    # 创建示例顶点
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
    hugegraph_config.add_edge("transaction", user1, user2, {
        "amount": 100,
        "timestamp": "2024-01-01"
    })
    
    hugegraph_config.add_edge("transaction", user2, user3, {
        "amount": 200,
        "timestamp": "2024-01-02"
    })
    
    # 查询用户统计
    stats = hugegraph_config.get_user_stats()
    print("User stats:", stats)
    
    # 查找欺诈团伙
    fraud_rings = hugegraph_config.find_fraud_rings()
    print("Fraud rings:", fraud_rings)
    
    hugegraph_config.close()