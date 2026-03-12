from neo4j import GraphDatabase

class Neo4jConfig:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", password="password"):
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
    
    def connect(self):
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            print("Connected to Neo4j successfully")
        except Exception as e:
            print(f"Failed to connect to Neo4j: {e}")
    
    def close(self):
        if self.driver:
            self.driver.close()
            print("Neo4j connection closed")
    
    def run_query(self, query, parameters=None):
        if not self.driver:
            print("Not connected to Neo4j")
            return None
        
        with self.driver.session() as session:
            result = session.run(query, parameters)
            return [record.data() for record in result]
    
    def create_user_node(self, user_id, user_type):
        query = """
        MERGE (u:User {id: $user_id, type: $user_type})
        RETURN u
        """
        return self.run_query(query, {"user_id": user_id, "user_type": user_type})
    
    def create_transaction_edge(self, from_user, to_user, amount, timestamp):
        query = """
        MATCH (u1:User {id: $from_user})
        MATCH (u2:User {id: $to_user})
        MERGE (u1)-[r:TRANSACTION {amount: $amount, timestamp: $timestamp}]->(u2)
        RETURN r
        """
        return self.run_query(query, {
            "from_user": from_user,
            "to_user": to_user,
            "amount": amount,
            "timestamp": timestamp
        })
    
    def find_fraud_rings(self, min_size=3):
        query = """
        CALL algo.community.louvain(
            'User',
            'TRANSACTION',
            {direction: 'BOTH', weightProperty: 'amount', includeIntermediateCommunities: true, partitionProperty: 'community'}
        )
        YIELD communityCount, iterations, loadMillis, computeMillis, writeMillis
        
        MATCH (u:User)
        WITH u.community AS community, collect(u) AS members
        WHERE size(members) >= $min_size
        RETURN community, members, size(members) AS size
        """
        return self.run_query(query, {"min_size": min_size})
    
    def find_shortest_path(self, from_user, to_user):
        query = """
        MATCH (u1:User {id: $from_user}), (u2:User {id: $to_user})
        MATCH path = shortestPath((u1)-[*..10]->(u2))
        RETURN path
        """
        return self.run_query(query, {"from_user": from_user, "to_user": to_user})
    
    def get_user_stats(self):
        query = """
        MATCH (u:User)
        RETURN u.type AS type, count(*) AS count
        """
        return self.run_query(query)

if __name__ == "__main__":
    # 示例使用
    neo4j_config = Neo4jConfig()
    neo4j_config.connect()
    
    # 创建示例节点和边
    neo4j_config.create_user_node("user1", "normal")
    neo4j_config.create_user_node("user2", "normal")
    neo4j_config.create_user_node("user3", "fraud")
    
    neo4j_config.create_transaction_edge("user1", "user2", 100, "2024-01-01")
    neo4j_config.create_transaction_edge("user2", "user3", 200, "2024-01-02")
    neo4j_config.create_transaction_edge("user3", "user1", 50, "2024-01-03")
    
    # 查询用户统计
    stats = neo4j_config.get_user_stats()
    print("User stats:", stats)
    
    # 查找欺诈团伙
    fraud_rings = neo4j_config.find_fraud_rings()
    print("Fraud rings:", fraud_rings)
    
    neo4j_config.close()