# src/models/constant_embedding.py
import os
import torch
from transformers import AlbertTokenizer, AlbertModel

class ConstantEmbedder:
    """
    使用 ALBERT 将日志常量部分编码为语义向量
    """
    def __init__(self, model_dir=None, device=None):
        """
        model_dir: 本地 ALBERT 模型目录，包含 config.json, pytorch_model.bin, spiece.model 等
        device: "cuda" 或 "cpu"
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # 修正：从train.py所在目录（src）拼接本地模型路径，与train.py的路径逻辑一致
        self.model_dir = model_dir or os.path.join(os.path.dirname(__file__), "../../albert-base-v2-tokenizer")

        # 加载 tokenizer
        self.tokenizer = AlbertTokenizer.from_pretrained(self.model_dir)
        # 加载模型
        self.model = AlbertModel.from_pretrained(self.model_dir)
        self.model.to(self.device)
        self.model.eval()
        print(f"✅ ALBERT 模型已加载: {self.model_dir}，设备: {self.device}")

    @torch.no_grad()
    def encode(self, texts, batch_size=32):
        """
        texts: list of str
        batch_size: 分批处理，避免显存爆炸
        返回: torch.Tensor, shape = [len(texts), hidden_size]
        """
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            enc = self.tokenizer(batch_texts,
                                 padding=True,
                                 truncation=True,
                                 return_tensors="pt",
                                 max_length=128)
            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # 取 [CLS] token 表示作为句子嵌入
            cls_embeds = outputs.last_hidden_state[:,0,:]  # [batch, hidden_size]
            embeddings.append(cls_embeds.cpu())
        return torch.cat(embeddings, dim=0)

# ---------- 测试 ----------
# if __name__ == "__main__":
#     embedder = ConstantEmbedder()
#     sample_texts = [
#         "INFO dfs.DataNode$DataXceiver Getting block VAR src IP <PORT> dest IP <PORT>",
#         "INFO dfs.FSNamesystem BLOCK* NameSystem.allocateBlock mnt hadoop job.jar VAR"
#     ]
#     embs = embedder.encode(sample_texts)
#     print(f"输入数量: {len(sample_texts)}, 嵌入形状: {embs.shape}")
