import torch
from torch.utils.data import DataLoader, random_split
from dataset_loader import LogBlockDataset  # 注意这里改为新类
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch):
    """
    batch: list of dict, 每个 dict 包含 blk_id, input_ids [num_events, max_length], attention_mask, label
    """
    blk_ids = [b["blk_id"] for b in batch]
    labels = torch.stack([b["label"] for b in batch])

    # 对事件序列进行 padding，保证 batch 内 num_events 统一
    input_ids_list = [b["input_ids"] for b in batch]
    attention_mask_list = [b["attention_mask"] for b in batch]

    # num_events 不同，需要 pad_sequence
    padded_input_ids = pad_sequence(input_ids_list, batch_first=True, padding_value=0)  # [batch, max_num_events, max_length]
    padded_attention_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)

    return {
        "blk_id": blk_ids,
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask,
        "label": labels
    }


def create_dataloaders(log_json_path, label_file, batch_size=8, train_ratio=0.8, max_events=50, max_length=128):
    # 1️⃣ 创建 Dataset
    dataset = LogBlockDataset(
        log_json_path=log_json_path,
        label_file=label_file,
        max_events=max_events,
        max_length=max_length
    )

    # 2️⃣ 按比例划分训练/验证集
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    # 3️⃣ DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    print(f"✅ Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
    return train_loader, val_loader


# ---------- 测试 ----------
# if __name__ == "__main__":
#     log_json_path = "data/processed/structured_logs.json"
#     label_file = "data/raw/blocks_grouped_memory_labels.csv"

#     train_loader, val_loader = create_dataloaders(log_json_path, label_file, batch_size=4)

#     # 测试读取一批数据
#     for batch in train_loader:
#         print("Batch blk_ids:", batch["blk_id"])
#         print("input_ids shape:", batch["input_ids"].shape)  # [batch, max_num_events, max_length]
#         print("attention_mask shape:", batch["attention_mask"].shape)
#         print("labels:", batch["label"])
#         break
