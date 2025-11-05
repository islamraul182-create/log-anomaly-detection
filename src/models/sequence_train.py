# src/models/sequence_train.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models.graph_embedding import GraphEmbedding
from models.constant_embedding import ConstantEmbedder

# ----------------------------
# 1️⃣ 数据集（修改：新增graph_builder参数）
# ----------------------------
class LogSequenceDataset(torch.utils.data.Dataset):
    def __init__(self, log_texts, blk_ids, graph_embedder, constant_embedder, labels):
        self.graph_embedder = graph_embedder
        self.constant_embedder = constant_embedder
        self.log_texts = log_texts
        self.blk_ids = blk_ids
        self.labels = labels


    def __len__(self):
        return len(self.log_texts)

    def __getitem__(self, idx):
        blks = self.blk_ids[idx]
        label = self.labels[idx]

        var_embeds = torch.stack([
            self.graph_embedder.get_node_embedding(b) 
            if b in self.graph_embedder.node_to_index  # 使用 node_to_index 映射判断是否存在
            else torch.zeros(self.graph_embedder.dim, device=self.graph_embedder.device)
            for b in blks
        ])

        const_embeds = self.constant_embedder(self.log_texts[idx])
        fused = torch.cat([var_embeds, const_embeds], dim=1)
        return fused, label



# ----------------------------
# 2️⃣ LSTM 模型（保持不变）
# ----------------------------
class LogLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1):
        super().__init__()
        self.linear_fusion = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """x: [batch, seq_len, input_dim]"""
        fused = torch.relu(self.linear_fusion(x))
        lstm_out, _ = self.lstm(fused)
        out = torch.sigmoid(self.output_layer(lstm_out))  # [batch, seq_len, 1]
        return out

# ----------------------------
# 3️⃣ 训练函数（保持不变）
# ----------------------------
def train_model(dataset, model, epochs=10, batch_size=2, lr=1e-3):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for fused, label in loader:
            fused = fused.to(device)
            # 确保label形状与模型输出一致（[batch] -> [batch, seq_len, 1]）
            label = label.unsqueeze(1).unsqueeze(2).expand(-1, fused.shape[1], -1).to(device)
            optimizer.zero_grad()
            out = model(fused)
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{epochs}, Loss: {total_loss/len(loader):.4f}")
    print("✅ 模型训练完成！")
    return model
# ----------------------------
# 4️⃣ 测试用例
# ----------------------------
# if __name__ == "__main__":
#     # 假设我们已经有训练好的图嵌入对象
#     hetero_data = ...  # 使用你的 LogGraphBuilder 生成的 HeteroData
#     graph_embedder = GraphEmbedding(hetero_data, embedding_dim=16)
#     # 如果有已训练节点嵌入，可以用 graph_embedder.load("graph_embeds.pt")
#     graph_embedder.train_node2vec(epochs=10, lr=0.01)

#     constant_embedder = ConstantEmbedder()

#     # 构造示例数据
#     log_texts = [
#         ["INFO blk VAR src IP dest IP", "WARN blk VAR timeout"],
#         ["INFO blk VAR allocate", "ERROR blk VAR failed"]
#     ]
#     blk_ids = [
#         ["blk1", "blk2"],
#         ["blk2", "blk3"]
#     ]
#     labels = [0, 1]  # 第一条正常，第二条异常

#     dataset = LogSequenceDataset(log_texts, blk_ids, graph_embedder, constant_embedder, labels)
#     input_dim = graph_embedder.embedding_dim + 768  # 768 为 ALBERT hidden size

#     model = LogLSTM(input_dim=input_dim)
#     trained_model = train_model(dataset, model, epochs=20)
