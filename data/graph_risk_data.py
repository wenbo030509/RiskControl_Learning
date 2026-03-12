import pickle
import os
import csv


def generate_graph_risk_data():
    """生成图风险分析数据
    
    Returns:
        graph: GraphRiskAnalysis对象
    """
    from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis
    
    # 生成示例图数据
    graph = GraphRiskAnalysis()
    
    # 添加正常用户
    for i in range(1, 21):
        graph.add_node(f'user_{i}', {"type": "normal"})
    
    # 添加欺诈用户
    for i in range(21, 31):
        graph.add_node(f'user_{i}', {"type": "fraud"})
    
    # 添加正常用户之间的边
    for i in range(1, 21):
        for j in range(i + 1, min(i + 4, 21)):
            graph.add_edge(f'user_{i}', f'user_{j}', weight=1.0)
    
    # 添加欺诈用户之间的紧密连接（形成团伙）
    for i in range(21, 31):
        for j in range(21, 31):
            if i != j:
                graph.add_edge(f'user_{i}', f'user_{j}', weight=2.0)
    
    # 添加欺诈用户与正常用户的连接
    for i in range(21, 26):
        graph.add_edge(f'user_{i}', f'user_{i - 20}', weight=0.5)
    
    return graph


def save_graph_risk_data(graph, file_path="data/datasets/graph_risk_data.pkl"):
    """保存图风险数据到文件（同时保存pkl和csv格式）
    
    Args:
        graph: GraphRiskAnalysis对象
        file_path: 保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 保存pkl格式
    data = {
        "nodes": graph.get_nodes(),
        "edges": graph.get_edges(),
        "n_nodes": len(graph.graph.nodes()),
        "n_edges": len(graph.graph.edges()),
        "description": "图风险分析数据，用于训练图风险分析模型"
    }
    
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"图风险数据已保存到: {file_path}")
    
    # 保存csv格式 - 节点信息
    csv_nodes_path = file_path.replace('.pkl', '_nodes.csv')
    with open(csv_nodes_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['node_id', 'type'])
        
        for node_id, attributes in data["nodes"]:
            node_type = attributes.get('type', 'unknown')
            writer.writerow([node_id, node_type])
    
    print(f"图风险数据已保存到: {csv_nodes_path} (CSV格式，便于阅读)")
    
    # 保存csv格式 - 边信息
    csv_edges_path = file_path.replace('.pkl', '_edges.csv')
    with open(csv_edges_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['source', 'target', 'weight'])
        
        for source, target, attributes in data["edges"]:
            weight = attributes.get('weight', 1.0)
            writer.writerow([source, target, weight])
    
    print(f"图风险数据已保存到: {csv_edges_path} (CSV格式，便于阅读)")


def load_graph_risk_data(file_path="data/datasets/graph_risk_data.pkl"):
    """从文件加载图风险数据
    
    Args:
        file_path: 文件路径
        
    Returns:
        graph: GraphRiskAnalysis对象
    """
    from core_ai.graph_algorithm.graph_risk_analysis import GraphRiskAnalysis
    
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    # 创建图对象
    graph = GraphRiskAnalysis()
    
    # 添加节点
    for node_id, attributes in data["nodes"]:
        graph.add_node(node_id, attributes)
    
    # 添加边
    for source, target, attributes in data["edges"]:
        if 'weight' in attributes:
            weight = attributes['weight']
            other_attrs = {k: v for k, v in attributes.items() if k != 'weight'}
            graph.add_edge(source, target, weight=weight, attributes=other_attrs)
        else:
            graph.add_edge(source, target, **attributes)
    
    print(f"从 {file_path} 加载图风险数据，节点数: {data['n_nodes']}, 边数: {data['n_edges']}")
    return graph


if __name__ == "__main__":
    # 生成示例数据
    graph = generate_graph_risk_data()
    
    # 保存数据
    save_graph_risk_data(graph)
    
    # 加载数据
    graph_loaded = load_graph_risk_data()
    
    print(f"原始图节点数: {len(graph.graph.nodes())}, 加载图节点数: {len(graph_loaded.graph.nodes())}")
    print(f"原始图边数: {len(graph.graph.edges())}, 加载图边数: {len(graph_loaded.graph.edges())}")
