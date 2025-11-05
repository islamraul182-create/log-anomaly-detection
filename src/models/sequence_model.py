# src/models/sequence_model.py
import torch
import torch.nn as nn

class GraphALBERTLSTM(nn.Module):
    """
    将图嵌入 (变量) 与 ALBERT 嵌入 (常量) 融合后送入 LSTM
    """
    def __init__(self, var_dim, const_dim, hidden_dim=64, lstm_layers=1, output_dim=1, dropout=0.2):
        """
        var_dim: 图嵌入维度
        const_dim: 常量 ALBERT 向量维度
        hidden_dim: LSTM 隐藏层维度
        lstm_layers: LSTM 层数
        output_dim: 输出维度，1=异常分数
        """
        super().__init__()
        self.fusion = nn.Linear(var_dim + const_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=lstm_layers,
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()  # 输出异常分数 [0,1]

    def forward(self, var_embeds, const_embeds):
        """
        var_embeds: [batch, seq_len, var_dim]
        const_embeds: [batch, seq_len, const_dim]
        """
        # 1️⃣ 拼接
        x = torch.cat([var_embeds, const_embeds], dim=-1)  # [batch, seq_len, var+const]

        # 2️⃣ 线性融合
        x = self.fusion(x)
        x = self.relu(x)

        # 3️⃣ LSTM
        out, _ = self.lstm(x)  # [batch, seq_len, hidden_dim]

        # 4️⃣ 输出异常分数 (对每个时间步)
        out = self.dropout(out)
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

# ----------------- 测试 -----------------
# if __name__ == "__main__":
#     batch_size = 2
#     seq_len = 5
#     var_dim = 5
#     const_dim = 128  # ALBERT 输出维度默认 128
#     hidden_dim = 64

#     # 假数据
#     var_embeds = torch.randn(batch_size, seq_len, var_dim)
#     const_embeds = torch.randn(batch_size, seq_len, const_dim)

#     model = GraphALBERTLSTM(var_dim, const_dim, hidden_dim)
#     outputs = model(var_embeds, const_embeds)

#     print("输出形状:", outputs.shape)  # [batch, seq_len, 1]
#     print("示例输出:", outputs[0])
