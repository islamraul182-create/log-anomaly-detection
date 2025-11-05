import torch
from torch.utils.data import Dataset
from transformers import AlbertTokenizer
import os

# ---------- 加载本地 tokenizer ----------
tokenizer_dir = os.path.join(os.path.dirname(__file__), "../albert-base-v2-tokenizer")
tokenizer = AlbertTokenizer.from_pretrained(tokenizer_dir)

class LogDataset(Dataset):
    """
    PyTorch Dataset for log templates (cleaned).
    Converts each log entry into ALBERT input tensors.
    """
    def __init__(self, log_entries, max_length=128):
        self.log_entries = log_entries
        self.max_length = max_length
        # 使用全局 tokenizer
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.log_entries)

    def __getitem__(self, idx):
        entry = self.log_entries[idx]

        # ✅ 优先使用 clean_template
        text = entry.get('clean_template', entry.get('template', ''))

        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        # 标签（目前默认0，可在后续任务中更新）
        label = entry.get('label', 0)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.long)
        }

# ---------- 测试用 ----------
# if __name__ == "__main__":
#     # 测试几条日志
#     sample_logs = [
#         {"clean_template": "INFO dfs.DataNode$DataXceiver Getting block VAR src IP <PORT> dest IP <PORT>", "label": 0},
#         {"clean_template": "INFO dfs.FSNamesystem BLOCK* NameSystem.allocateBlock mnt hadoop job.jar VAR", "label": 1}
#     ]
#     dataset = LogDataset(sample_logs)
#     print(f"Total entries: {len(dataset)}")
#     for i in range(len(dataset)):
#         item = dataset[i]
#         print(item)
