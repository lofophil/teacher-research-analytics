# -*- coding: utf-8 -*-
"""
作者合作网络（Top200 节点，80 个标签，交互式 HTML）
依赖：
    pip install metaknowledge fa2 pyvis jinja2 matplotlib
"""

import os
import itertools
from collections import Counter

import metaknowledge as mk
import pandas as pd
import numpy as np
import networkx as nx
from networkx.algorithms import community

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, is_color_like

# ForceAtlas2
try:
    from fa2 import ForceAtlas2
    HAS_FA2 = True
except ImportError:
    HAS_FA2 = False

# pyvis 用于交互式 HTML
try:
    from pyvis.network import Network
    HAS_PYVIS = True
except ImportError:
    HAS_PYVIS = False


# ===============================
# 0. 路径
# ===============================

wos_txt_path = r"D:\\教师发展样态识别与评估\\keti_wos.txt"
out_dir = r"D:\\教师发展样态识别与评估"
os.makedirs(out_dir, exist_ok=True)


# ===============================
# 1. 读取 WoS 文本
# ===============================

RC = mk.RecordCollection(wos_txt_path)

# ===============================
# 2. 提取作者信息
# ===============================

records = []
for rec in RC:
    authors = rec.authors
    authors = [a.strip() for a in authors if isinstance(a, str) and a.strip()]
    records.append({"UT": rec.UT, "authors": authors})

df = pd.DataFrame(records)


# ===============================
# 3. 构建作者合作网络
# ===============================

edge_counter_auth = Counter()

for authors in df["authors"]:
    if not isinstance(authors, list) or len(authors) < 2:
        continue

    uniq_authors = list(dict.fromkeys(authors))
    if len(uniq_authors) < 2:
        continue

    for a, b in itertools.combinations(sorted(uniq_authors), 2):
        edge_counter_auth[(a, b)] += 1

G_auth = nx.Graph()
G_auth.add_weighted_edges_from([(a, b, w) for (a, b), w in edge_counter_auth.items()])


# ===============================
# 4. 计算指标与子图
# ===============================

def compute_metrics(G):
    deg = dict(G.degree())
    wdeg = dict(G.degree(weight="weight"))
    betw = nx.betweenness_centrality(G, weight="weight")

    return pd.DataFrame({
        "node": list(G.nodes()),
        "degree": [deg[n] for n in G.nodes()],
        "weighted_degree": [wdeg[n] for n in G.nodes()],
        "betweenness": [betw[n] for n in G.nodes()],
    })


def build_topN_author_subgraph(G, N=200, min_edge_weight=1, min_degree=1):
    """
    TopN + 边权≥min_edge_weight + 度≥min_degree + 取最大连通分量
    """
    if G.number_of_nodes() == 0:
        return nx.Graph()

    deg = dict(G.degree())
    top_nodes = set(sorted(deg, key=deg.get, reverse=True)[:N])

    H = nx.Graph()
    for u, v, data in G.edges(data=True):
        if u in top_nodes and v in top_nodes and data.get("weight", 1) >= min_edge_weight:
            H.add_edge(u, v, weight=data["weight"])

    # 删除度太小节点
    low_deg_nodes = [n for n, d in H.degree() if d < min_degree]
    H.remove_nodes_from(low_deg_nodes)

    if H.number_of_nodes() == 0:
        return nx.Graph()

    comps = list(nx.connected_components(H))
    largest = max(comps, key=len)
    return H.subgraph(largest).copy()


# 颜色转换：支持 RGBA / RGB / "lightgrey" 等字符串
def rgba_to_hex(c):
    if isinstance(c, str):
        if is_color_like(c):
            return to_hex(c)
        return "#999999"
    try:
        return to_hex(c)
    except Exception:
        return "#999999"


# ===============================
# 5. 绘图（只保存 HTML）
# ===============================

def draw_author_network_topN(
        G, out_path, title,
        N_authors=200, label_topK=80, min_edge_weight=1):

    if not HAS_PYVIS:
        raise RuntimeError("未安装 pyvis，请运行：pip install pyvis jinja2")

    # ---------- 构建子图 ----------
    G_core = build_topN_author_subgraph(G, N_authors, min_edge_weight)
    if G_core.number_of_nodes() == 0:
        raise RuntimeError("TopN 子图为空，无法绘制。")

    df_metric = compute_metrics(G_core).sort_values("degree", ascending=False)
    metric_dict = df_metric.set_index("node").to_dict("index")
    label_nodes = df_metric["node"].head(label_topK).tolist()

    # ---------- 社区划分（合作圈） ----------
    communities = list(community.greedy_modularity_communities(G_core))
    node2com = {n: cid for cid, com in enumerate(communities) for n in com}
    n_com = max(len(communities), 1)
    palette = plt.cm.tab20(np.linspace(0, 1, n_com))

    # ---------- ForceAtlas2 布局：适中参数，便于聚类分散 ----------
    if HAS_FA2:
        fa2 = ForceAtlas2(
            outboundAttractionDistribution=True,
            linLogMode=False,
            adjustSizes=False,
            edgeWeightInfluence=1.0,
            jitterTolerance=0.8,
            barnesHutOptimize=True,
            barnesHutTheta=1.2,
            scalingRatio=15.0,   # ★ 适中缩放：社区分开但不太发散
            gravity=200.0,        # ★ 适中重力：防止过度聚拢
            strongGravityMode=False,
        )
        pos = fa2.forceatlas2_networkx_layout(G_core, iterations=2000)
    else:
        pos = nx.spring_layout(G_core, k=0.4, iterations=500, seed=42)

    # ---------- 节点大小 ----------
    wdeg = dict(G_core.degree(weight="weight"))
    max_w = max(wdeg.values()) if wdeg else 1

    node_sizes = []
    for n in G_core.nodes():
        freq_norm = wdeg[n] / max_w
        size = 1 + 15 * np.sqrt(freq_norm)  # 频次开方缩放
        node_sizes.append(size)

    # ---------- 边宽与颜色 ----------
    edge_widths = []
    edge_colors = []
    for u, v in G_core.edges():
        w = G_core[u][v].get("weight", 1)
        edge_widths.append(0.4 + 0.6 * np.log1p(w))
        if node2com[u] == node2com[v]:
            edge_colors.append(palette[node2com[u]])
        else:
            edge_colors.append("lightgrey")

    # ---------- 创建交互式网络（只用我们算好的布局，不再物理模拟） ----------
    scale = 500.0
    net = Network(
        height="850px",
        width="100%",
        bgcolor="#ffffff",
        font_color="#000000",
        directed=False,
        notebook=False
    )
    # 关闭物理模拟：防止晃动
    net.set_options('{"physics": {"enabled": false}}')
    # ⚠️ 关键：不再调用 net.barnes_hut()，避免浏览器里再跑物理模拟导致“刺猬图”
    # 节点 physics=False，但 pyvis 仍支持拖动并保持位置，非常适合手动微调

    # ---------- 加节点（含 tooltip） ----------
    for i, n in enumerate(G_core.nodes()):
        x, y = pos[n]
        size = float(node_sizes[i])
        color_hex = rgba_to_hex(palette[node2com[n]])

        m = metric_dict[n]
        tooltip = (
            f"<b>{n}</b><br>"
            f"度数: {m['degree']}<br>"
            f"加权度: {m['weighted_degree']:.2f}<br>"
            f"介数中心性: {m['betweenness']:.4f}"
        )

        net.add_node(
            n,
            label=n if n in label_nodes else "",
            title=tooltip,
            x=float(x * scale),
            y=float(-y * scale),   # 反转 y，视觉更自然
            size=size,
            color=color_hex,
            physics=False          # ★ 固定在我们计算好的位置，但可以用鼠标拖动
        )

    # ---------- 加边 ----------
    for (u, v), w, col in zip(G_core.edges(), edge_widths, edge_colors):
        net.add_edge(
            u, v,
            width=float(w),
            color=rgba_to_hex(col)
        )

    net.write_html(out_path, notebook=False)


# ===============================
# 6. 调用：只输出 HTML
# ===============================

html_path = os.path.join(out_dir, "4.author_network.html")

draw_author_network_topN(
    G_auth,
    out_path=html_path,
    title="作者合作网络",
    N_authors=200,
    label_topK=80,
    min_edge_weight=1
)

