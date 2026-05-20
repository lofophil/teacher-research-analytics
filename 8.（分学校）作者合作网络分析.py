# -*- coding: utf-8 -*-
"""
作者合作网络：
—— 按单位（SO）分别绘制作者合作网络结构图（每一个单位，交互式 HTML）

数据来源：WoS 全文本 keti_wos.txt（metaknowledge 解析）

依赖：
    pip install metaknowledge fa2 pyvis
"""

import os
import re
import itertools
from collections import Counter

import metaknowledge as mk
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms import community
from pyvis.network import Network   # ★ 新增：用于交互式 HTML 绘图

# 尝试导入 ForceAtlas2；如未安装则退回 spring_layout（这里已不再用到）
try:
    from fa2 import ForceAtlas2
    HAS_FA2 = True
except ImportError:
    HAS_FA2 = False

# ===============================
# 0. 路径与基础设置
# ===============================

wos_txt_path = r"D:\教师发展样态识别与评估\keti_wos.txt"
out_dir = r"D:\教师发展样态识别与评估\（网页版）分学校作者合作网络报告图"
os.makedirs(out_dir, exist_ok=True)

# 按单位输出单独的合作网络图（html）的目录
unit_out_dir = os.path.join(out_dir)
os.makedirs(unit_out_dir, exist_ok=True)

if not os.path.exists(wos_txt_path):
    raise FileNotFoundError(f"找不到 WoS 文本文件：{wos_txt_path}")

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 1. 读取 WoS 全文本
# ===============================

RC = mk.RecordCollection(wos_txt_path)

# ===============================
# 2. 提取作者 + 单位信息
# ===============================

records = []

for rec in RC:
    # 作者
    authors = rec.authors
    authors = [a.strip() for a in authors if isinstance(a, str) and a.strip()]

    # 单位 SO：生成 keti_wos.txt 时，你已经把“单位/学校”映射为 SO
    try:
        so = rec["SO"]
    except Exception:
        so = ""
    if so is None:
        so = ""
    so = str(so).strip()

    records.append({
        "UT": rec.UT,
        "SO": so,
        "authors": authors,
    })

df = pd.DataFrame(records)

# 对单位名称做一个简单清洗，避免空单位干扰
df["SO_clean"] = df["SO"].fillna("").str.strip()
df = df[df["SO_clean"] != ""].copy()

# ===============================
# 3. 通用函数：从 authors 列构建作者合作网络
# ===============================

def build_author_graph_from_df(df_sub: pd.DataFrame,
                               min_edge_weight: int = 1) -> nx.Graph:
    """
    根据 df_sub['authors'] 构建作者合作网络：
    - 每条记录表示一篇课题/论文；
    - 一篇中的作者两两连边，权重为合作次数；
    - 只保留权重 >= min_edge_weight 的边。
    """
    edge_counter_auth = Counter()

    for authors in df_sub["authors"]:
        if not isinstance(authors, (list, tuple)) or len(authors) < 2:
            continue

        # 去掉空值 & 保持原顺序的去重
        uniq_authors = list(dict.fromkeys([a for a in authors if a]))
        if len(uniq_authors) < 2:
            continue

        for a, b in itertools.combinations(sorted(uniq_authors), 2):
            edge_counter_auth[(a, b)] += 1

    edges_author = [(a, b, w) for (a, b), w in edge_counter_auth.items()
                    if w >= min_edge_weight]

    G = nx.Graph()
    if edges_author:
        G.add_weighted_edges_from(edges_author)

    return G


# ===============================
# 4. 通用指标与子图函数
# ===============================

def compute_metrics(G: nx.Graph) -> pd.DataFrame:
    """计算度数、加权度、介数中心性"""
    if G.number_of_nodes() == 0:
        return pd.DataFrame(columns=["node", "degree", "weighted_degree", "betweenness"])

    deg = dict(G.degree())
    wdeg = dict(G.degree(weight="weight"))
    betw = nx.betweenness_centrality(G, weight="weight", normalized=True)

    return pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [deg[n] for n in G.nodes()],
        "weighted_degree": [wdeg[n] for n in G.nodes()],
        "betweenness": [betw[n] for n in G.nodes()]
    })


def build_topN_author_subgraph(G: nx.Graph,
                               N: int = 400,
                               min_edge_weight: int = 1,
                               min_degree: int = 1) -> nx.Graph:
    """
    从作者合作网络中提取前 N 个核心作者的子图：
    - 按度数排序选前 N；
    - 只保留这些作者之间边权 >= min_edge_weight 的边；
    - 删除所有度数 < min_degree 的节点；
    - 最终只保留“最大连通分量”（最大的合作圈）。
    """
    if G.number_of_nodes() == 0:
        return G.copy()

    # 1) 选 TopN 作者
    deg = dict(G.degree())
    top_nodes = sorted(deg, key=deg.get, reverse=True)[:N]
    top_nodes = set(top_nodes)

    # 2) 构建仅含 TopN 的子图，并按边权过滤
    H = nx.Graph()
    for u, v, data in G.edges(data=True):
        if u in top_nodes and v in top_nodes:
            w = data.get("weight", 1)
            if w >= min_edge_weight:
                H.add_edge(u, v, weight=w)

    if H.number_of_nodes() == 0:
        return H

    # 3) 删除所有度数 < min_degree 的节点
    low_deg_nodes = [n for n, d in H.degree() if d < min_degree]
    if low_deg_nodes:
        H.remove_nodes_from(low_deg_nodes)

    if H.number_of_nodes() == 0:
        return H

    # 4) 只保留“最大连通分量”
    comps = list(nx.connected_components(H))
    largest = max(comps, key=len)
    H_largest = H.subgraph(largest).copy()

    return H_largest


# ===============================
# 5. 绘图函数（交互式 HTML）：TopN 节点，增加标签数量
# ===============================

def rgba_to_hex(rgba):
    """将 matplotlib RGBA 转为 #RRGGBB 颜色字符串"""
    r, g, b, _ = rgba
    return "#{:02x}{:02x}{:02x}".format(
        int(r * 255), int(g * 255), int(b * 255)
    )


def draw_author_network_topN_html(G: nx.Graph,
                                  out_path: str,
                                  title: str,
                                  N_authors: int = 400,
                                  label_topK: int = 120,
                                  min_edge_weight: int = 1):
    """
    作者合作网络可视化（交互式 HTML）
    """

    if G.number_of_nodes() == 0:
        print(f"[跳过绘图] {title}：原始网络节点数为 0。")
        return

    # 1) TopN 作者子网
    G_core = build_topN_author_subgraph(
        G,
        N=N_authors,
        min_edge_weight=min_edge_weight
    )

    if G_core.number_of_nodes() == 0:
        print(f"[跳过绘图] {title}：Top{N_authors} 子网为空。")
        return

    # 2) 指标
    df_metric_core = compute_metrics(G_core)
    df_metric_core = df_metric_core.sort_values("degree", ascending=False)

    top50_nodes = set(df_metric_core["node"].head(50).tolist())

    # 3) 社区划分
    communities = list(community.greedy_modularity_communities(G_core))
    node2com = {n: cid for cid, com in enumerate(communities) for n in com}

    cmap = plt.cm.tab20
    palette_hex = [
        "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
        for (r, g, b, _) in cmap(np.linspace(0, 1, max(len(communities), 1)))
    ]

    # 4) 节点大小（整体调小）
    wdeg = dict(G_core.degree(weight="weight"))
    deg = dict(G_core.degree())
    betw = nx.betweenness_centrality(G_core, weight="weight")

    max_wdeg = max(wdeg.values()) if wdeg else 1

    # --- ★★ 节点整体调小 ★★----
    base_size = 10
    scale = 20
    # -------------------------

    # 5) 生成交互式网络
    net = Network(
        height="800px",
        width="100%",
        bgcolor="#ffffff",
        font_color="black",
        directed=False
    )
    net.force_atlas_2based()

    top_label_nodes = set(df_metric_core["node"].head(label_topK).tolist())

    for n in G_core.nodes():
        freq = wdeg.get(n, 1)
        freq_norm = freq / max_wdeg

        size = base_size + scale * np.sqrt(freq_norm)
        if n in top50_nodes:
            size *= 1.1

        color = palette_hex[node2com[n] % len(palette_hex)]

        # --- ★★ 悬停信息中文显示 ★★ ---
        title_html = (
            f"<b>{n}</b><br>"
            f"度数：{deg.get(n, 0)}<br>"
            f"加权度：{wdeg.get(n, 0)}<br>"
            f"介数中心性：{betw.get(n, 0):.4f}"
        )
        # ----------------------------------

        label = n if n in top_label_nodes else ""

        net.add_node(
            n,
            label=label,
            title=title_html,
            color=color,
            size=size
        )

    # 6) 边
    for u, v, data in G_core.edges(data=True):
        w = data.get("weight", 1)
        width = 0.4 + 0.7 * np.log1p(w)

        if node2com[u] == node2com[v]:
            color = palette_hex[node2com[u] % len(palette_hex)]
        else:
            color = "#bbbbbb"

        net.add_edge(u, v, value=w, width=width, color=color)

    # 7) 保存 HTML
    net.set_options("""
    var options = {
      "nodes": { "shape": "dot" },
      "edges": {
        "smooth": false,
        "color": { "inherit": false }
      },
      "interaction": { "hover": true, "tooltipDelay": 80 },
      "physics": {
        "solver": "forceAtlas2Based",
        "minVelocity": 0.75
      }
    }
    """)

    net.title = title
    net.write_html(out_path)

    print(f"[已保存 HTML] {out_path}")


# 辅助：把单位名称转为安全的文件名
def make_safe_filename(s: str, max_len: int = 40) -> str:
    if not s:
        return "UNIT_UNKNOWN"
    s = re.sub(r"[\\/:*?\"<>|]+", "_", s)
    s = re.sub(r"\s+", "_", s)
    if len(s) > max_len:
        s = s[:max_len]
    return s or "UNIT_UNKNOWN"


# ===============================
# 6. 按单位的作者合作网络结构图（每一个单位，HTML）
# ===============================

# 统计每个单位的记录数，按课题数量排序（方便你查看头部单位）
unit_stats = (
    df.groupby("SO_clean")["UT"]
    .count()
    .reset_index()
    .rename(columns={"UT": "n_records"})
    .sort_values("n_records", ascending=False)
)

print("单位数量：", len(unit_stats))
print(unit_stats.head(10))

# 对每一个单位都尝试绘图
for _, row in unit_stats.iterrows():
    unit_name = row["SO_clean"]
    n_rec = row["n_records"]

    df_unit = df[df["SO_clean"] == unit_name].copy()

    # 构建该单位内部的作者合作网络
    G_unit = build_author_graph_from_df(df_unit, min_edge_weight=1)

    # 如果作者数太少，跳过（比如 < 5 个作者）
    if G_unit.number_of_nodes() < 5:
        print(f"[跳过单位] {unit_name}：作者数 < 5（{G_unit.number_of_nodes()}）")
        continue

    safe_name = make_safe_filename(unit_name)
    out_html = os.path.join(
        unit_out_dir,
        f"author_network_{safe_name}.html"
    )

    title = f"{unit_name} 作者合作网络（Top 400 作者）"
    draw_author_network_topN_html(
        G_unit,
        out_path=out_html,
        title=title,
        N_authors=400,      # 每张图最多 400 个作者
        label_topK=120,     # 标注前 120 个高频作者
        min_edge_weight=1
    )

print("全部单位的作者合作网络交互式 HTML 图绘制完成。")
