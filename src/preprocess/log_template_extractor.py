import os
import re
import json
from collections import defaultdict


def clean_template(template: str) -> str:
    """（保持不变）"""
    template = re.sub(r'^(<\*>|VAR)\s*', '', template)
    template = re.sub(r'^\d+\s+', '', template)
    template = re.sub(r':\d+', ' <PORT>', template)
    template = template.replace('/<*>', ' IP')
    template = re.sub(r'[/,:]', ' ', template)
    template = template.replace('<*>', 'VAR')
    template = re.sub(r'(<PORT>\s*)+', '<PORT> ', template)
    template = re.sub(r'^\s*VAR\s+', '', template)
    template = re.sub(r'\s+', ' ', template).strip()
    return template


class DrainLogExtractor:
    """简化版 Drain 日志模板提取器"""

    def __init__(self, log_dir, variable_keys=None):
        self.log_dir = log_dir
        self.variable_keys = variable_keys or ["blk_", "IP", "timestamp"]
        self.templates = {}
        self.template_count = defaultdict(int)
        self.data = []

    def extract(self):
        template_id = 0
        total_lines = 0

        for fname in os.listdir(self.log_dir):
            file_path = os.path.join(self.log_dir, fname)
            if not os.path.isfile(file_path):
                continue

            print(f"Processing {file_path}...")
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # 跳过块标记
                if re.match(r"===== (blk_[\-\d]+) =====", line):
                    continue

                total_lines += 1

                # 提取变量信息
                vars_info = {}
                for key in self.variable_keys:
                    if key == "blk_":
                        m = re.search(r"(blk_[\-\d]+)", line)
                        vars_info["blk_id"] = m.group(1) if m else None
                    elif key == "IP":
                        m = re.findall(r"(\d+\.\d+\.\d+\.\d+)", line)
                        vars_info["IP"] = m if m else []
                    elif key == "timestamp":
                        m = re.match(r"(\d{6} \d{6})", line)
                        vars_info["timestamp"] = m.group(1) if m else None

                # 替换变量生成模板
                template = line
                for v in vars_info.values():
                    if v is None:
                        continue
                    if isinstance(v, list):
                        for vv in v:
                            template = template.replace(vv, "<*>")
                    else:
                        template = template.replace(v, "<*>")

                # 模板去重
                if template not in self.templates.values():
                    self.templates[template_id] = template
                    tid = template_id
                    template_id += 1
                else:
                    tid = [k for k, t in self.templates.items() if t == template][0]

                self.template_count[tid] += 1

                cleaned = clean_template(template)

                self.data.append({
                    "blk_id": vars_info.get("blk_id"),
                    "IP": vars_info.get("IP"),
                    "timestamp": vars_info.get("timestamp"),
                    "template_id": tid,
                    "template": template,
                    "clean_template": cleaned
                })

        print(f"Total log lines processed: {total_lines}")
        return self.data


# ---------- 主程序 ----------
if __name__ == "__main__":
    extractor = DrainLogExtractor(log_dir="/root/workspace/log-anomaly-detection/data/raw")
    structured_data = extractor.extract()

    print(f"✅ 提取完成，共 {len(structured_data)} 条日志。")

    # ✅ 创建保存目录
    output_dir = "data/processed"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "structured_logs.json")

    # ✅ 写入 JSON 文件
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(structured_data, f, indent=2, ensure_ascii=False)

    print(f"💾 结构化日志已保存到：{output_path}")
    print("Example:")
    for d in structured_data[:3]:
        print(d)
