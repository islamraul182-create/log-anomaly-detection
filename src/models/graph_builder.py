from collections import defaultdict
import torch
from torch_geometric.data import HeteroData
import datetime  # 新增：用于时间转换

def ip_to_region(ip):
    """根据 IP 映射所属区域"""
    try:
        parts = ip.split('.')
        if parts[0] == '10' and parts[1] == '250':
            return 'A'
        elif parts[0] == '10' and parts[1] == '251':
            third = int(parts[2])
            if 0 <= third <= 85:
                return 'B'
            elif 86 <= third <= 170:
                return 'C'
            else:
                return 'D'
        else:
            return 'Unknown'
    except:
        return 'Unknown'

# 新增：时间字符串转时间戳（假设格式为 "MMDDHH MMSS"，如 "081109 203518" 表示8月11日09点20分35秒18毫秒）
def timestamp_to_sec(timestamp_str):
    try:
        # 解析格式：月日时 分秒（忽略年份，假设在同一年）
        dt = datetime.datetime.strptime(timestamp_str, "%m%d%H %M%S")
        # 转换为当年的秒数（便于计算时间差）
        return dt.timestamp()
    except:
        # 解析失败时返回0（避免崩溃，可根据实际日志格式调整）
        return 0

class LogGraphBuilder:
    def __init__(self, logs):
        self.logs = logs
        self.blocks = set()
        self.ips = set()
        self.regions = set()
        self.edges = defaultdict(lambda: defaultdict(int))  # {(src_type, rel, dst_type): {(src,dst):weight}}
        self.ip_blk_map = defaultdict(list)  # {ip: [(blk, timestamp)]}

    def add_edge(self, src_type, rel, dst_type, src, dst, weight=1):
        key = (src_type, rel, dst_type)
        self.edges[key][(src, dst)] += weight

    def build_nodes_edges(self):
        # 1️⃣ blk->ip / ip->region
        for entry in self.logs:
            blk = entry.get("blk_id")
            ip_list = entry.get("IP", [])
            # 修改：将时间字符串转换为时间戳（数值）
            ts_str = entry.get("timestamp", "")
            ts = timestamp_to_sec(ts_str)  # 转换为秒级数值

            if blk:
                self.blocks.add(blk)
                for ip in ip_list:
                    self.ips.add(ip)
                    region = ip_to_region(ip)
                    self.regions.add(region)
                    self.add_edge("block", "blk-ip", "ip", blk, ip)
                    self.add_edge("ip", "ip-region", "region", ip, region)
                    self.ip_blk_map[ip].append((blk, ts))  # 存储转换后的时间戳

        # 2️⃣ IP-IP (同一日志内共现)
        for entry in self.logs:
            ip_list = entry.get("IP", [])
            for i in range(len(ip_list)):
                for j in range(i + 1, len(ip_list)):
                    self.add_edge("ip", "ip-ip", "ip", ip_list[i], ip_list[j])

        # 3️⃣ blk-blk (同一 IP 的块按时间顺序连接)
        for ip, blk_list in self.ip_blk_map.items():
            # 按转换后的时间戳排序（此时ts是数值，可正常排序）
            blk_list = sorted(blk_list, key=lambda x: x[1])
            for i in range(len(blk_list) - 1):
                blk1, t1 = blk_list[i]
                blk2, t2 = blk_list[i + 1]
                if blk1 != blk2:
                    # 现在t1和t2是数值，可正常计算差值
                    dt = max(1, t2 - t1)
                    weight = 1 / dt
                    self.add_edge("block", "blk-blk", "block", blk1, blk2, weight)

        # 4️⃣ region-region (通过同一日志内 IP 共现间接建立)
        region_pairs = set()
        for entry in self.logs:
            regions = list(set(ip_to_region(ip) for ip in entry.get("IP", [])))
            for i in range(len(regions)):
                for j in range(i + 1, len(regions)):
                    region_pairs.add((regions[i], regions[j]))
        for r1, r2 in region_pairs:
            self.add_edge("region", "region-region", "region", r1, r2)

    def to_hetero_data(self, block_feats=None, ip_feats=None, region_feats=None):
        data = HeteroData()

        # 节点特征
        block_list = list(self.blocks)
        ip_list = list(self.ips)
        region_list = list(self.regions)

        data['block'].x = torch.stack([block_feats[b] for b in block_list]) if block_feats else torch.zeros(len(block_list), 1)
        data['ip'].x = torch.stack([ip_feats[ip] for ip in ip_list]) if ip_feats else torch.zeros(len(ip_list), 1)
        data['region'].x = torch.stack([region_feats[r] for r in region_list]) if region_feats else torch.zeros(len(region_list), 1)

        # 索引映射
        block2idx = {b: i for i, b in enumerate(block_list)}
        ip2idx = {ip: i for i, ip in enumerate(ip_list)}
        region2idx = {r: i for i, r in enumerate(region_list)}

        # 添加边
        for (src_type, rel, dst_type), pair_weights in self.edges.items():
            src_idx, dst_idx, edge_weight = [], [], []
            for (src, dst), w in pair_weights.items():
                src_map = block2idx if src_type=="block" else ip2idx if src_type=="ip" else region2idx
                dst_map = block2idx if dst_type=="block" else ip2idx if dst_type=="ip" else region2idx
                if src in src_map and dst in dst_map:
                    src_idx.append(src_map[src])
                    dst_idx.append(dst_map[dst])
                    edge_weight.append(w)
            if src_idx:
                data[src_type, rel, dst_type].edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
                data[src_type, rel, dst_type].edge_weight = torch.tensor(edge_weight, dtype=torch.float)

        return data

# if __name__ == "__main__":
#     # 示例日志
#     logs = [
#         {"timestamp": 1, "blk_id": "blk1", "IP": ["10.251.215.16", "10.250.19.102"]},
#         {"timestamp": 2, "blk_id": "blk2", "IP": ["10.251.31.242", "10.251.65.203"]},
#         {"timestamp": 3, "blk_id": "blk3", "IP": ["10.250.13.188", "10.251.39.160"]},
#     ]

#     builder = LogGraphBuilder(logs)
#     builder.build_nodes_edges()
#     data = builder.to_hetero_data()

#     # 输出统计
#     print("\n=== 图结构统计 ===")
#     print("Block 节点数量:", len(builder.blocks))
#     print("IP 节点数量:", len(builder.ips))
#     print("Region 节点数量:", len(builder.regions))
#     print("\n=== 边类型与数量 ===")
#     for (src_type, rel, dst_type), edge_dict in builder.edges.items():
#         print(f"{src_type}-{rel}->{dst_type}: {len(edge_dict)} 条边")
#         # 如果想看具体节点对
#         for (src, dst), w in edge_dict.items():
#             print(f"  {src} -> {dst}, weight={w}")


