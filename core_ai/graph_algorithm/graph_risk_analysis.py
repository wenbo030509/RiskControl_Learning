import networkx as nx
import numpy as np
from sklearn.cluster import DBSCAN

class GraphRiskAnalysis:
    def __init__(self):
        self.graph = nx.Graph()
    
    def add_node(self, node_id, attributes=None):
        if attributes is None:
            attributes = {}
        self.graph.add_node(node_id, **attributes)
    
    def add_edge(self, source, target, weight=1.0, attributes=None):
        if attributes is None:
            attributes = {}
        self.graph.add_edge(source, target, weight=weight, **attributes)
    
    def get_nodes(self):
        return list(self.graph.nodes(data=True))
    
    def get_edges(self):
        return list(self.graph.edges(data=True))
    
    def calculate_degree_centrality(self):
        return nx.degree_centrality(self.graph)
    
    def calculate_betweenness_centrality(self):
        return nx.betweenness_centrality(self.graph)
    
    def detect_communities(self):
        # 使用 Louvain 算法检测社区
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(self.graph)
            return partition
        except ImportError:
            print("Please install python-louvain package: pip install python-louvain")
            return {}
    
    def detect_anomalies(self, threshold=0.5):
        # 基于中心性检测异常节点
        centrality = self.calculate_degree_centrality()
        mean_centrality = np.mean(list(centrality.values()))
        std_centrality = np.std(list(centrality.values()))
        
        anomalies = []
        for node, score in centrality.items():
            if score > mean_centrality + 2 * std_centrality:
                anomalies.append((node, score))
        
        return anomalies
    
    def detect_fraud_ring(self, min_size=3):
        # 检测欺诈团伙
        communities = self.detect_communities()
        fraud_rings = []
        
        # 统计每个社区的大小
        community_sizes = {}
        for node, community in communities.items():
            if community not in community_sizes:
                community_sizes[community] = 0
            community_sizes[community] += 1
        
        # 筛选大小超过阈值的社区
        for community, size in community_sizes.items():
            if size >= min_size:
                ring_nodes = [node for node, c in communities.items() if c == community]
                fraud_rings.append(ring_nodes)
        
        return fraud_rings
    
    def calculate_similarity(self, node1, node2):
        # 计算两个节点的相似度
        neighbors1 = set(self.graph.neighbors(node1))
        neighbors2 = set(self.graph.neighbors(node2))
        
        if not neighbors1 and not neighbors2:
            return 0.0
        
        intersection = len(neighbors1 & neighbors2)
        union = len(neighbors1 | neighbors2)
        return intersection / union
    
    def predict_connections(self, threshold=0.5):
        # 预测可能的关联
        possible_connections = []
        nodes = list(self.graph.nodes())
        
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                node1 = nodes[i]
                node2 = nodes[j]
                
                if not self.graph.has_edge(node1, node2):
                    similarity = self.calculate_similarity(node1, node2)
                    if similarity >= threshold:
                        possible_connections.append((node1, node2, similarity))
        
        return possible_connections
    
    def visualize(self, output_file=None):
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(self.graph)
        nx.draw(self.graph, pos, with_labels=True, node_size=500, node_color='lightblue', font_size=10)
        
        if output_file:
            plt.savefig(output_file)
        else:
            plt.show()

