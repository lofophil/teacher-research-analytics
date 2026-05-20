# -*- coding: utf-8 -*-
"""
使用 HanLP 从 WoS 全文本的【中文标题】中提取教育类主题词，
然后构造 文献×主题 矩阵，并做因子分析（Factor Analysis），
并绘制 Scree Plot、因子载荷热力图、因子–主题网络图。
"""

import os
import re
from collections import Counter

import hanlp
from hanlp.pretrained import tok
import numpy as np
import pandas as pd
from factor_analyzer import FactorAnalyzer, calculate_kmo, calculate_bartlett_sphericity
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# =============================== #
# 0. 路径设置
# =============================== #

wos_txt_path = r"D:\教师发展样态识别与评估\keti_wos.txt"
out_dir = r"D:\教师发展样态识别与评估"
os.makedirs(out_dir, exist_ok=True)

if not os.path.exists(wos_txt_path):
    raise FileNotFoundError(f"找不到 WoS 文本文件：{wos_txt_path}")

# 中文显示设置（按需）
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows: SimHei / simsun
plt.rcParams['axes.unicode_minus'] = False

# ================= 1. HanLP 分词 + 规则 =================
tokenizer = hanlp.load(tok.UD_TOK_MMINILMV2L6)

struct_stopwords = {
    "研究", "探究", "分析", "浅析", "初探", "实践", "案例",
    "模式", "策略", "路径", "构建", "探索", "设计", "发展",
    "优化", "提升", "提高", "促进", "对策", "思考", "问题",
    "意义", "影响", "作用",
    "的", "和", "与", "及", "在", "中", "对", "从", "关于",
    "基于", "一种", "几个", "之", "——",
}

theme_suffixes = (
    "研究", "探究", "实践", "案例", "路径", "策略", "模式",
    "方法", "途径", "方案", "分析", "初探", "尝试", "探索"
)

edu_roots = [
    "教育", "教学", "课堂", "课程", "学习", "素养", "能力", "评价",
    "管理", "德育", "心理", "健康", "家校", "家园", "共育",
    "阅读", "写作", "写字", "表达", "思维", "探究", "合作",
    "自主", "创新", "劳动", "信息化", "数字化", "融合",
    "项目化", "游戏化", "情境", "翻转课堂", "课后服务", "校本",
    "作业", "减负", "双减", "师资", "教师", "教研",
    "核心素养", "课程思政", "综合实践", "职业体验"
]

extra_keep = {"双减", "互联网", "互联网+", "新课标", "新课程标准", "核心素养"}

activity_filter = {
    "诗画融合", "口风琴校本课程", "专递课堂", "空中课堂",
    "阿护", "微笑", "心灵", "幸福种子", "润心工程",
    "特色活动", "主题活动", "情境创设"
}


def is_edu_theme(phrase: str) -> bool:
    phrase = phrase.strip()
    if not phrase:
        return False
    if phrase in extra_keep:
        return True
    return any(root in phrase for root in edu_roots)


def normalize_theme(phrase: str) -> str:
    phrase = phrase.strip()
    for suf in theme_suffixes:
        if phrase.endswith(suf) and len(phrase) > len(suf) + 1:
            phrase = phrase[: -len(suf)]
            break
    return phrase.strip("、，。・ ")


def tokenize_title_hanlp(title, min_len: int = 2):
    s = str(title).strip()
    if s == "":
        return []
    tokens = tokenizer(s)
    cleaned = []
    for tok_ in tokens:
        tok_ = tok_.strip()
        if tok_ == "":
            continue
        if re.fullmatch(r"[\W_]+", tok_):   # 纯符号
            continue
        if re.fullmatch(r"\d+", tok_):      # 纯数字
            continue
        if tok_ in struct_stopwords:
            continue
        if len(tok_) < min_len:
            continue
        cleaned.append(tok_)
    # 去重但保序
    return list(dict.fromkeys(cleaned))


def build_candidates_edu(tokens):
    cand = set()

    # 1-gram
    for t in tokens:
        if 2 <= len(t) <= 8 and is_edu_theme(t):
            cand.add(normalize_theme(t))

    # 2-gram
    for i in range(len(tokens) - 1):
        phrase = tokens[i] + tokens[i + 1]
        if 3 <= len(phrase) <= 8 and is_edu_theme(phrase):
            cand.add(normalize_theme(phrase))

    # 3-gram
    for i in range(len(tokens) - 2):
        phrase = tokens[i] + tokens[i + 1] + tokens[i + 2]
        if 4 <= len(phrase) <= 9 and is_edu_theme(phrase):
            cand.add(normalize_theme(phrase))

    cand = {c for c in cand if c not in activity_filter and len(c) >= 2}
    return list(cand)


# ================= 2. 解析 WoS 标题 =================

def parse_wos_titles(txt_path):
    """
    只按 TI 字段解析标题。
    每次遇到 TI 开头的新行开始记录，遇到 ER 结束一篇。
    支持多行标题（继续行以三空格开头）。
    """
    titles = []
    current_title = None
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw = line.rstrip("\n")
            if len(raw) < 3:
                continue
            tag = raw[:2]
            if tag == "TI":
                if current_title:
                    titles.append(current_title.strip())
                current_title = raw[3:].strip()
            elif tag == "ER":
                if current_title:
                    titles.append(current_title.strip())
                    current_title = None
            else:
                if current_title is not None and raw.startswith("   "):
                    current_title += " " + raw.strip()
    if current_title:
        titles.append(current_title.strip())
    return titles

titles = parse_wos_titles(wos_txt_path)

# HanLP 分词 & 主题候选
all_tokens = [tokenize_title_hanlp(t) for t in titles]
all_candidates = [build_candidates_edu(toks) for toks in all_tokens]

# ================= 3. 构造 文献×主题 矩阵 =================

all_terms_flat = []
for cand_list in all_candidates:
    all_terms_flat.extend(cand_list)

term_counts = Counter(all_terms_flat)

MIN_FREQ = 25      # 可以先试 4
MAX_VARS = 200    # 只保留频次最高的前 200 个主题，图也会清爽很多

# 先过滤出频次≥MIN_FREQ 的主题，再按频次从高到低排序，取前 MAX_VARS 个
freq_items = [(t, c) for t, c in term_counts.items() if c >= MIN_FREQ]
freq_items_sorted = sorted(freq_items, key=lambda x: x[1], reverse=True)
top_terms = [t for t, c in freq_items_sorted[:MAX_VARS]]

vocab = sorted(top_terms)

if len(vocab) < 5:
    raise ValueError(
        "筛选后的主题数 < 5，不适合做因子分析。请降低 MIN_FREQ 或检查主题抽取规则。"
    )

rows = []
for cand_list in all_candidates:
    theme_set = set(cand_list)
    row = [1 if term in theme_set else 0 for term in vocab]
    rows.append(row)

doc_ids = [f"DOC_{i+1:04d}" for i in range(len(titles))]
X = pd.DataFrame(rows, index=doc_ids, columns=vocab)

# ================= 4. KMO & Bartlett 球形检验 =================
print("\n>>> 计算 KMO 与 Bartlett 球形检验 ...")

# 先删除“没有任何主题”的文献（全 0 行）
row_nonzero_mask = (X.sum(axis=1) > 0)
X_rows_kept = X.loc[row_nonzero_mask, :]

# 再删除“完全不出现”的主题（全 0 列）
non_zero_cols = X_rows_kept.columns[(X_rows_kept != 0).any(axis=0)]
X_use = X_rows_kept[non_zero_cols]

kmo_all, kmo_model = calculate_kmo(X_use)
chi_square_value, p_value = calculate_bartlett_sphericity(X_use)

print(f"KMO 总体值：{kmo_model:.3f}  （>0.6 通常认为可以做因子分析）")
print(f"Bartlett: χ² = {chi_square_value:.2f}, p = {p_value:.4g}")

# ========= 4.1 额外：去掉高度共线的主题，避免相关矩阵奇异 =========
while True:
    corr = X_use.corr()
    # 计算矩阵秩
    rank = np.linalg.matrix_rank(corr.values)
    nvar = corr.shape[0]
    if rank == nvar:
        break

    # 找出绝对相关系数最大的非对角元
    corr_vals = corr.abs().values
    np.fill_diagonal(corr_vals, 0)
    max_idx = np.unravel_index(np.argmax(corr_vals), corr_vals.shape)
    i, j = max_idx
    max_corr = corr_vals[i, j]
    if max_corr < 0.99:
        break

    col_i = corr.index[i]
    col_j = corr.index[j]
    # 简单策略：删掉后者
    X_use = X_use.drop(columns=[col_j])

# ================= 4.2 自动识别因子数（根据特征值） =================
corr = X_use.corr().values
# eigh 返回的是按升序排列的特征值
eigvals, eigvecs = np.linalg.eigh(corr)
eigvals_sorted = eigvals[::-1]  # 降序
components = np.arange(1, len(eigvals_sorted) + 1)

print("前 10 个特征值：", np.round(eigvals_sorted[:10], 3))

# Kaiser 标准：特征值 > 1 的个数
n_kaiser = int((eigvals_sorted > 1.0).sum())
# 限制在 [2, 8] 区间内（你可以按需要调整上限/下限）
N_FACTORS = max(2, min(14, n_kaiser))

# ================= 5. 因子分析（主轴法，直接用原始数据） =================

fa = FactorAnalyzer(
    n_factors=N_FACTORS,
    rotation="varimax",
    method="principal",   # ⭐ 用主轴法
    # 不要设置 is_corr_matrix，让它自己从 X_use 算相关矩阵
)

fa.fit(X_use)

# 载荷矩阵
loadings = pd.DataFrame(
    fa.loadings_,
    index=X_use.columns,
    columns=[f"Factor{i+1}" for i in range(N_FACTORS)]
)
loadings["max_loading"] = loadings.abs().max(axis=1)
loadings["max_factor"] = loadings.abs().idxmax(axis=1)

# ================= 6. 可视化结果（HTML 交互版） =================

# 公共载荷矩阵
fac_cols = [c for c in loadings.columns if c.startswith("Factor")]
L = loadings[fac_cols].copy()

# 只保留 |载荷|>=0.40 的主题
L_use = L[L.abs().max(axis=1) >= 0.40]

# ---------- 6.1 因子载荷热力图（Plotly 交互式 HTML） ----------
import plotly.graph_objects as go

df_plot = L_use.copy()

# 准备 hover 信息（含载荷值 + 显著性）
hover_text = []
for y in range(df_plot.shape[0]):
    row_hover = []
    for x in range(df_plot.shape[1]):
        val = df_plot.iloc[y, x]
        if np.isnan(val):
            row_hover.append("无数据")
        else:
            # 显著性规则（和你原来的保持一致）
            if abs(val) >= 0.70:
                sig = "***"
            elif abs(val) >= 0.50:
                sig = "**"
            elif abs(val) >= 0.30:
                sig = "*"
            else:
                sig = ""
            row_hover.append(
                f"主题词：{df_plot.index[y]}<br>"
                f"因子：{df_plot.columns[x]}<br>"
                f"载荷值：{val:.2f}{sig}"
            )
    hover_text.append(row_hover)

# 自定义颜色（蓝 → 白 → 橙红）
colorscale_custom = [
    [0.0, "#6E91FD"],
    [0.5, "#FFFFFF"],
    [1.0, "#F46D43"]
]

fig_hm = go.Figure(
    data=go.Heatmap(
        z=df_plot.values,
        x=df_plot.columns,
        y=df_plot.index,
        text=hover_text,
        hoverinfo="text",
        colorscale=colorscale_custom,
        zmid=0,
        colorbar=dict(title="载荷值")
    )
)

fig_hm.update_layout(
    title="因子载荷热力图（交互式）",
    xaxis_title="因子",
    yaxis_title="主题词",
    width=900,
    height=max(500, len(df_plot) * 20),
    font=dict(size=10)
)

heatmap_html = os.path.join(out_dir, "3.factor_heatmap.html")
fig_hm.write_html(heatmap_html, include_plotlyjs="cdn")

# ---------- 6.2 因子–主题网络图（Pyvis 交互式 HTML） ----------
from pyvis.network import Network
import json

L_abs = L.abs()
max_factor = L_abs.idxmax(axis=1)
max_loading = L_abs.max(axis=1)

threshold = 0.20   # 你现在用的是 0.2
mask = max_loading >= threshold

themes_sel = L.index[mask]
max_factor_sel = max_factor[mask]
max_loading_sel = max_loading[mask]

# 先用 NetworkX 建图
G = nx.Graph()

# 因子节点
for f in fac_cols:
    G.add_node(f, type="factor")

# 主题节点 + 边
for topic in themes_sel:
    f = max_factor_sel.loc[topic]
    w = float(max_loading_sel.loc[topic])
    G.add_node(topic, type="theme", loading=w, factor=f)
    G.add_edge(topic, f, weight=w)

net = Network(
    height="800px",
    width="100%",
    bgcolor="#ffffff",
    font_color="black",
    notebook=False
)

# 打开交互 & 物理布局（使用合法 JSON）
options_dict = {
    "interaction": {
        "hover": True,
        "dragNodes": True,
        "zoomView": True
    },
    "physics": {
        "enabled": True,
        "stabilization": {"iterations": 150},
        "barnesHut": {
            "gravitationalConstant": -8000,
            "centralGravity": 0.3,
            "springLength": 120,
            "springConstant": 0.03
        }
    }
}

net.set_options(json.dumps(options_dict))

# ------------ 字体大小设定（方式二：分别指定） ---------------
font_factor = {'size': 50, 'color': '#000000'}  # 因子节点字体
font_theme = {'size': 30, 'color': '#000000'}   # 主题节点字体


# 添加节点
for node, data in G.nodes(data=True):

    ntype = data.get("type", "theme")

    # ----- 因子节点 -----
    if ntype == "factor":
        color = "#E64B35"     # 红
        size = 40             # 比主题节点更大
        title = f"因子：{node}"
        net.add_node(
            node,
            label=node,
            color=color,
            size=size,
            title=title,
            font=font_factor      # ⭐ 因子节点字体大小在这里
        )

    # ----- 主题节点 -----
    else:
        color = "#8DC3FF"     # 蓝
        loading_val = data.get("loading", 0.4)
        size = 10 + 25 * loading_val
        factor_name = data.get("factor", "")
        title = (
            f"主题：{node}<br>"
            f"所属因子：{factor_name}<br>"
            f"最大载荷：{loading_val:.2f}"
        )
        net.add_node(
            node,
            label=node,
            color=color,
            size=size,
            title=title,
            font=font_theme      # ⭐ 主题节点字体大小在这里
        )

# 添加边
for u, v, data in G.edges(data=True):
    w = data.get("weight", 0.4)
    net.add_edge(
        u, v,
        value=w,
        width=1 + 3 * w,
        color="#888888",
        title=f"载荷：{w:.2f}"
    )

# 保存 HTML
network_html = os.path.join(out_dir, "3.theme_network.html")
net.write_html(network_html)
