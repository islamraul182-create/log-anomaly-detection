import os
import json
import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import AlbertTokenizer
from .config import TOKENIZER_PATH


class LogBlockDataset(Dataset):
    def __init__(self, log_json_path, label_file=None, max_events=None, max_length=128):
        self.max_events = max_events
        self.max_length = max_length

        # 1️⃣ 加载日志 JSON（保持不变）...
        with open(log_json_path, "r", encoding="utf-8") as f:
            log_entries = json.load(f)

        self.block_events = {}
        self.block_labels_json = {}
        for entry in log_entries:
            blk_id = entry.get("blk_id")
            text = entry.get("clean_template", entry.get("template", ""))
            if not blk_id:
                continue
            self.block_events.setdefault(blk_id, []).append(text)
            label = entry.get("label")
            if label is not None:
                if isinstance(label, str):
                    label = 1 if label.lower() in ["anomaly", "abnormal", "1"] else 0
                self.block_labels_json[blk_id] = int(label)

        # 2️⃣ CSV 标签（保持不变）...
        self.labels_csv = {}
        if label_file and os.path.exists(label_file):
            label_df = pd.read_csv(label_file)
            for _, row in label_df.iterrows():
                blk = str(row["BlockId"])
                lbl = 1 if str(row["Label"]).lower() in ["anomaly", "abnormal", "1"] else 0
                self.labels_csv[blk] = lbl

        # 3️⃣ 合并标签（保持不变）...
        self.labels = {**self.labels_csv, **self.block_labels_json}
        self.blocks = []
        for blk_id, events in self.block_events.items():
            if blk_id not in self.labels:
                continue
            if self.max_events:
                events = events[:self.max_events]
            self.blocks.append({
                "blk_id": blk_id,
                "events": events,
                "label": self.labels[blk_id]
            })

        # 4️⃣ ALBERT tokenizer（修改：强制本地加载，删除远程降级）
        if not os.path.exists(TOKENIZER_PATH):
            raise FileNotFoundError(f"❌ 本地Tokenizer路径不存在: {TOKENIZER_PATH}，请检查路径配置")
        self.tokenizer = AlbertTokenizer.from_pretrained(TOKENIZER_PATH)

        print(f"✅ 有效块: {len(self.blocks)}")
        
    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, idx):
        block = self.blocks[idx]
        events = block["events"]
        label = block["label"]

        encodings = [self.tokenizer(
            e,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        ) for e in events]

        input_ids = torch.stack([e["input_ids"].squeeze() for e in encodings])
        attention_mask = torch.stack([e["attention_mask"].squeeze() for e in encodings])

        return {
            "blk_id": block["blk_id"],
            "events": events,  # 新增原文本
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long)
        }

    def get_texts_and_blk_ids(self):
        """打通到 LogSequenceDataset"""
        log_texts = [b["events"] for b in self.blocks]
        blk_ids = [[b["blk_id"]]*len(b["events"]) for b in self.blocks]
        labels = [b["label"] for b in self.blocks]
        return log_texts, blk_ids, labels


# ---------- 测试 ----------
# if __name__ == "__main__":
#     dataset = LogBlockDataset(
#         log_json_path="data/processed/structured_logs.json",
#         label_file="data/raw/blocks_grouped_memory_labels.csv",
#         max_events=50,
#         max_length=128
#     )

#     print(f"Total blocks: {len(dataset)}")
#     for i in range(2):
#         blk = dataset[i]
#         print(f"Block: {blk['blk_id']}, Label: {blk['label']}, #Events: {blk['input_ids'].shape[0]}")
#         print(blk['input_ids'].shape, blk['attention_mask'].shape)
