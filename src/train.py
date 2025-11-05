# src/train.py
from utils.dataset_loader import LogBlockDataset
from models.constant_embedding import ConstantEmbedder
from models.graph_builder import LogGraphBuilder
from models.graph_embedding import GraphEmbedding
from models.sequence_train import LogSequenceDataset, LogLSTM, train_model
import os
import json  # 新增：用于加载原始日志

# ⚡ 设置 transformers 离线模式
os.environ["TRANSFORMERS_OFFLINE"] = "1"

def main():
    # 1️⃣ 数据集
    log_json_path = "data/processed/logs.json"
    label_file = "data/processed/labels.csv"
    dataset = LogBlockDataset(log_json_path, label_file=label_file)
    log_texts, blk_ids, labels = dataset.get_texts_and_blk_ids()

    # 新增：加载原始日志条目（供图构建使用）
    with open(log_json_path, "r", encoding="utf-8") as f:
        raw_logs = json.load(f)  # 原始日志包含IP、timestamp等字段

    # 2️⃣ 构建图（修改：传入原始日志条目，而非聚合后的blocks）
    graph_builder = LogGraphBuilder(raw_logs)  # 关键修改
    graph_builder.build_nodes_edges()
    hetero_data = graph_builder.to_hetero_data()

    graph_embedder = GraphEmbedding(hetero_data)
    graph_embedder.train_node2vec()  # 现在能正常生成边

    # 3️⃣ 常量嵌入
    albert_path = os.path.join(os.path.dirname(__file__), "albert-base-v2-tokenizer")
    if not os.path.exists(albert_path):
        raise FileNotFoundError(f"❌ 本地 ALBERT 模型路径不存在: {albert_path}")

    constant_embedder = ConstantEmbedder(model_dir=albert_path)

    # 4️⃣ 构建序列 Dataset
    seq_dataset = LogSequenceDataset(log_texts, blk_ids, graph_embedder, constant_embedder, labels)

    # 5️⃣ LSTM 模型训练
    input_dim = graph_embedder.embedding_dim + constant_embedder.model.config.hidden_size
    model = LogLSTM(input_dim)
    train_model(seq_dataset, model)

if __name__ == "__main__":
    main()