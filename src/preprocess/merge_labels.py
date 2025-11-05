import json
import pandas as pd
import os

structured_path = "data/processed/structured_logs.json"
label_path = "/root/workspace/log-anomaly-detection/data/raw/blocks_grouped_memory_labels.csv"
output_path = "data/processed/logs.json"

# 读取结构化日志
with open(structured_path, "r", encoding="utf-8") as f:
    logs = json.load(f)

# 读取标签
labels = pd.read_csv(label_path)
label_dict = dict(zip(labels["BlockId"], labels["Label"]))

# 合并
for entry in logs:
    blk_id = entry.get("blk_id")
    entry["label"] = label_dict.get(blk_id, 0)  # 默认为0

# 保存
os.makedirs("data/processed", exist_ok=True)
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(logs, f, indent=2, ensure_ascii=False)

print(f"✅ 合并完成，共 {len(logs)} 条日志。输出文件：{output_path}")

# ✅ 保存 logs.json 后，顺手生成 labels.csv
labels_csv_path = "data/processed/labels.csv"
df = pd.DataFrame([
    {"BlockId": log["blk_id"], "Label": log["label"]}
    for log in logs if log.get("blk_id")
])
df.to_csv(labels_csv_path, index=False, encoding="utf-8")
print(f"✅ labels.csv 已生成：{labels_csv_path}")
