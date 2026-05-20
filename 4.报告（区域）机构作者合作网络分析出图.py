# -*- coding: utf-8 -*-
"""
作者合作网络（Top200 节点，80 个标签）
数据来源：WoS 全文本 keti_wos.txt（metaknowledge 解析）

依赖：
    pip install metaknowledge fa2
"""

import os
import itertools
from collections import Counter

import metaknowledge as mk
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms import community

# 尝试导入 ForceAtlas2；如未安装则退回 spring_layout
try:
    from fa2 import ForceAtlas2
    HAS_FA2 = True
except ImportError:
    HAS_FA2 = False

# ===============================
# 0. 路径与基础设置
# ===============================

wos_txt_path = r"D:\教师发展样态识别与评估\keti_wos.txt"
out_dir = r"D:\教师发展样态识别与评估"
os.makedirs(out_dir, exist_ok=True)

if not os.path.exists(wos_txt_path):
    raise FileNotFoundError(f"找不到 WoS 文本文件：{wos_txt_path}")

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 1. 读取 WoS 全文本
# ===============================

RC = mk.RecordCollection(wos_txt_path)

# ===============================
# 2. 提取作者信息
# ===============================

records = []

for rec in RC:
    authors = rec.authors
    authors = [a.strip() for a in authors if isinstance(a, str) and a.strip()]

    records.append({
        "UT": rec.UT,
        "authors": authors,
    })

df = pd.DataFrame(records)
# ===============================
# 3. 构建作者合作网络
# ===============================


edge_counter_auth = Counter()

for authors in df["authors"]:
    if not isinstance(authors, (list, tuple)) or len(authors) < 2:
        continue

    uniq_authors = list(dict.fromkeys([a for a in authors if a]))
    if len(uniq_authors) < 2:
        continue

    for a, b in itertools.combinations(sorted(uniq_authors), 2):
        edge_counter_auth[(a, b)] += 1

edges_author = [(a, b, w) for (a, b), w in edge_counter_auth.items()]
G_auth = nx.Graph()
G_auth.add_weighted_edges_from(edges_author)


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
                               N: int = 200,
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
            if w >= min_edge_weight:        # 现在默认 1 次合作就保留
                H.add_edge(u, v, weight=w)

    if H.number_of_nodes() == 0:
        return H

    # 3) 删除所有度数 < min_degree 的节点（默认 1，相当于不删叶子）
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
# 5. 绘图函数：Top200 节点，80 个标签
# ===============================

def draw_author_network_topN(G: nx.Graph,
                             out_path: str,
                             title: str,
                             N_authors: int = 200,
                             label_topK: int = 80,   # ★ 默认改为 80 个标签
                             min_edge_weight: int = 2,
                             figsize=(6, 6),
                             dpi: int = 600):
    """
    作者合作网络可视化（Top N_authors）：
    - 节点大小：按加权度频次的平方根线性缩放；
    - 标签：只打前 label_topK 个作者，字体大小同样按频次平方根缩放；
    - 颜色：按社区划分，不同合作圈子不同颜色；
    - 连线颜色：与节点社区颜色一致（跨社区连线为浅灰色）；
    - 布局：只保留最大合作圈，并用较强重力收拢到中心。
    """
    if G.number_of_nodes() == 0:
        print(f"[跳过绘图] {title}：原始网络节点数为 0。")
        return

    # 1) TopN 作者子网（只保留最大连通分量）
    G_core = build_topN_author_subgraph(
        G,
        N=N_authors,
        min_edge_weight=min_edge_weight
    )

    if G_core.number_of_nodes() == 0:
        print(f"[跳过绘图] {title}：Top{N_authors} 子网为空。")
        return

    # 2) 指标（用于排序和区分 Top50）
    df_metric_core = compute_metrics(G_core)
    df_metric_core = df_metric_core.sort_values("degree", ascending=False)
    top50_nodes = set(df_metric_core["node"].head(50).tolist())

    # 3) 布局：优先 ForceAtlas2，强重力收拢
    if HAS_FA2:
        forceatlas2 = ForceAtlas2(
            outboundAttractionDistribution=True,
            linLogMode=False,
            adjustSizes=False,
            edgeWeightInfluence=1.0,
            jitterTolerance=0.6,
            barnesHutOptimize=True,
            barnesHutTheta=1.0,
            scalingRatio=4.0,   # 缩放比：你自己已调好的值
            gravity=8.0,        # 重力：你自己已调好的值
            strongGravityMode=False,
        )
        pos = forceatlas2.forceatlas2_networkx_layout(G_core, iterations=2500)
    else:
        pos = nx.spring_layout(G_core, k=0.2, iterations=400, seed=42)

    # 4) 节点大小：按加权度频次的平方根线性缩放
    wdeg = dict(G_core.degree(weight="weight"))
    max_wdeg = max(wdeg.values()) if wdeg else 1

    node_sizes = []
    for n in G_core.nodes():
        freq = wdeg[n]
        freq_norm = freq / max_wdeg
        base_size = 18
        scale = 35
        size = base_size + scale * np.sqrt(freq_norm)
        if n in top50_nodes:
            size *= 1.4
        node_sizes.append(size)

    # 5) 社区（合作圈子）着色
    communities = list(community.greedy_modularity_communities(G_core))
    node2com = {n: cid for cid, com in enumerate(communities) for n in com}

    cmap = plt.cm.tab20
    n_com = max(len(communities), 1)
    palette = cmap(np.linspace(0, 1, n_com))

    node_colors = [palette[node2com[n]] for n in G_core.nodes()]

    # 6) 边：颜色随社区变化，跨社区边为浅灰色
    edge_colors = []
    edge_widths = []
    for u, v in G_core.edges():
        w = G_core[u][v].get("weight", 1)
        width = 0.4 + 0.6 * np.log1p(w)
        edge_widths.append(width)

        if node2com[u] == node2com[v]:
            edge_colors.append(palette[node2com[u]])
        else:
            edge_colors.append("lightgrey")

    plt.figure(figsize=figsize, dpi=dpi)

    nx.draw_networkx_edges(
        G_core, pos,
        width=edge_widths,
        edge_color=edge_colors,
        alpha=0.4
    )

    nx.draw_networkx_nodes(
        G_core, pos,
        node_size=node_sizes,
        node_color=node_colors,
        alpha=0.95,
        linewidths=0.4,
        edgecolors="white"
    )

    # 7) 标签：度数前 label_topK 个作者，字体大小按频次平方根缩放
    top_label_nodes = df_metric_core["node"].head(label_topK).tolist()
    for n in top_label_nodes:
        x, y = pos[n]
        freq = wdeg[n]
        freq_norm = freq / max_wdeg
        base_fs = 4
        scale_fs = 6
        fs = base_fs + scale_fs * np.sqrt(freq_norm)
        plt.text(
            x, y, n,
            fontsize=fs,
            fontfamily="SimHei",
            ha="center",
            va="center"
        )

    plt.axis("off")
    plt.title(title, fontsize=11)
    plt.tight_layout()
    # ★ 保存为 PDF：只要 out_path 是 .pdf 即可，这里保持通用写法
    plt.savefig(out_path, dpi=dpi)

# ===============================
# 6. 作者合作网络：绘图
# ===============================

if G_auth.number_of_nodes() == 0:
    print("[警告] 作者合作网络节点为 0，跳过绘图。")
else:
    # ★ 输出文件改为 PDF
    author_fig_path = os.path.join(out_dir, "4.author_network.pdf")
    draw_author_network_topN(
        G_auth,
        out_path=author_fig_path,
        title="作者合作网络（Top 200 作者）",
        N_authors=200,
        label_topK=80,   # ★ 这里显式设为 80 个标签
        min_edge_weight=1   # 合作至少 1 次
    )

