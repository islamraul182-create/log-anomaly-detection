# 文件: src/models/graph_embedding.py

import torch
from torch_geometric.nn import Node2Vec
from torch_geometric.utils import to_undirected
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.loader import NeighborLoader
import random
from .graph_builder import LogGraphBuilder


class GraphEmbedding:
    """
    基于随机游走的节点嵌入生成类
    适用于你的时序异构图（Block, IP, Region）
    """
    def __init__(self, hetero_data: HeteroData, embedding_dim=32, walk_length=10, context_size=5):
        self.data = hetero_data
        self.embedding_dim = embedding_dim
        self.walk_length = walk_length
        self.context_size = context_size
        self.node_embeddings = {}

    def build_metapath_edges(self):
        """
        将异构图的多种关系转成适合 Node2Vec 的“同质化图”
        为了简单起见，将所有边类型转换成无向边
        """
        # 收集所有边
        edge_index_list = []
        node_mapping = {}
        start_idx = 0

        for node_type in self.data.node_types:
            num_nodes = self.data[node_type].x.shape[0]
            node_mapping[node_type] = {i: start_idx + i for i in range(num_nodes)}
            start_idx += num_nodes

        total_nodes = start_idx

        for (src_type, rel, dst_type) in self.data.edge_types:
            e_index = self.data[src_type, rel, dst_type].edge_index
            # 转换节点编号到全局索引
            src_global = torch.tensor([node_mapping[src_type][i.item()] for i in e_index[0]], dtype=torch.long)
            dst_global = torch.tensor([node_mapping[dst_type][i.item()] for i in e_index[1]], dtype=torch.long)
            edges = torch.stack([src_global, dst_global])
            edge_index_list.append(edges)

        # 合并所有边
        edge_index = torch.cat(edge_index_list, dim=1)
        edge_index = to_undirected(edge_index, num_nodes=total_nodes)
        self.edge_index = edge_index
        self.node_mapping = node_mapping
        self.total_nodes = total_nodes

    def train_node2vec(self, epochs=50, lr=0.01):
        """
        使用 Node2Vec 训练节点向量
        """
        self.build_metapath_edges()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        edge_index = self.edge_index.to(device)

        model = Node2Vec(
            edge_index,
            embedding_dim=self.embedding_dim,
            walk_length=self.walk_length,
            context_size=self.context_size,
            walks_per_node=10,
            num_negative_samples=1,
            sparse=True
        ).to(device)

        loader = model.loader(batch_size=128, shuffle=True)
        optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)

        model.train()
        for epoch in range(epochs):
            total_loss = 0
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(device), neg_rw.to(device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch+1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

        self.node_embeddings = model.embedding.weight.detach().cpu()
        print("节点嵌入训练完成！")

    def get_embedding(self, node_type, idx):
        """
        获取指定类型节点的嵌入向量
        """
        mapping = self.node_mapping[node_type][idx]
        return self.node_embeddings[mapping]
    
    def get_node_embedding(self, blk_id):
        # 默认 blk_id 属于 block 类型
        # blk_id -> index
        idx_map = self.node_mapping['block']
        if blk_id not in idx_map:
            raise KeyError(f"{blk_id} 不在图节点中")
        idx = idx_map[blk_id]
        return self.node_embeddings[idx]



# if __name__ == "__main__":
#     from models.graph_builder import LogGraphBuilder

#     # === 测试日志数据 ===
#     logs = [
#         {"timestamp": 1, "blk_id": "blk1", "IP": ["10.251.1.1", "10.250.1.1"]},
#         {"timestamp": 2, "blk_id": "blk2", "IP": ["10.251.2.1", "10.251.3.1"]},
#         {"timestamp": 3, "blk_id": "blk3", "IP": ["10.250.2.1", "10.251.4.1"]},
#     ]

#     builder = LogGraphBuilder(logs)
#     builder.build_nodes_edges()
#     hetero_data = builder.to_hetero_data()

#     # === 训练图嵌入 ===
#     ge = GraphEmbedding(hetero_data, embedding_dim=16, walk_length=5, context_size=3)
#     ge.train_node2vec(epochs=20, lr=0.01)

#     # === 查看节点向量示例 ===
#     print("\n=== 节点嵌入示例 ===")
#     for i, blk in enumerate(builder.blocks):
#         emb = ge.get_embedding("block", i)
#         print(f"{blk} -> {emb[:5]} ...")  # 只打印前5个维度
