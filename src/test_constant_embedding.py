# src/test_constant_embedding.py
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # ⚡ 强制 transformers 离线模式

import torch
from models.constant_embedding import ConstantEmbedder

def main():
    # 初始化 embedder
    embedder = ConstantEmbedder()  # 默认会加载 src/albert-base-v2-tokenizer

    # 测试文本
    sample_texts = [
        "INFO dfs.DataNode$DataXceiver Getting block VAR src IP <PORT> dest IP <PORT>",
        "INFO dfs.FSNamesystem BLOCK* NameSystem.allocateBlock mnt hadoop job.jar VAR"
    ]

    # 生成 embedding
    embeddings = embedder.encode(sample_texts)
    print(f"输入数量: {len(sample_texts)}, 嵌入形状: {embeddings.shape}")

    # 打印前两个向量示例
    for i, emb in enumerate(embeddings[:2]):
        print(f"向量 {i} 前5维: {emb[:5].tolist()}")

if __name__ == "__main__":
    main()
