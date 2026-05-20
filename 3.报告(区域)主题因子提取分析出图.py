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
# ================= 6. 可视化结果 =================
# ===== 6.1 因子载荷热力图（自定义颜色 + 数值 + 显著性） =====
import matplotlib.colors as mcolors

fac_cols = [c for c in loadings.columns if c.startswith("Factor")]
L = loadings[fac_cols].copy()

# 只保留 |载荷|>=0.40 的
L_use = L[L.abs().max(axis=1) >= 0.40]

# === 颜色方案：根据你提供的图（紫蓝 → 白 → 橙红） ===
cmap = mcolors.LinearSegmentedColormap.from_list(
    "custom_diverging",
    ["#6E91FD", "#FFFFFF", "#F46D43"]
)

plt.figure(figsize=(10, max(6, len(L_use) * 0.28)))

sns.heatmap(
    L_use,
    cmap=cmap,
    center=0,
    linewidths=0.8,  # 网格线
    linecolor='white',
    cbar_kws={'label': '载荷值'},
    annot=False
)

plt.title("因子载荷热力图", fontsize=14)
plt.xlabel("因子", fontsize=12)
plt.ylabel("主题词", fontsize=12)

# ==== 在热力图上标注数值 + 显著性 ====
for y in range(L_use.shape[0]):
    for x in range(L_use.shape[1]):
        val = L_use.iloc[y, x]
        if np.isnan(val):
            continue

        # 显著性规则
        if abs(val) >= 0.70:
            sig = "***"
        elif abs(val) >= 0.50:
            sig = "**"
        elif abs(val) >= 0.30:
            sig = "*"
        else:
            sig = ""

        plt.text(
            x + 0.5, y + 0.5,
            f"{val:.2f}{sig}",
            ha='center', va='center',
            fontsize=7,
            color='black'
        )

plt.tight_layout()

pdf_path = os.path.join(out_dir, "3.factor_heatmap.pdf")
plt.savefig(pdf_path)
plt.close()

# ===== 6.2 因子–主题网络图（网格 + 星状布局） =====
L_abs = L.abs()
max_factor = L_abs.idxmax(axis=1)
max_loading = L_abs.max(axis=1)

threshold = 0.2
mask = max_loading >= threshold

themes_sel = L.index[mask]
max_factor_sel = max_factor[mask]
max_loading_sel = max_loading[mask]

G = nx.Graph()

# 因子节点
for f in fac_cols:
    G.add_node(f, bipartite=0, type="factor")

# 主题节点 + 边
for topic in themes_sel:
    f = max_factor_sel.loc[topic]
    w = max_loading_sel.loc[topic]
    G.add_node(topic, bipartite=1, type="theme", loading=float(w), factor=f)
    G.add_edge(topic, f, weight=float(w))

# ---------- 1) 网格布局：因子在多行多列的网格上 ----------
pos = {}
n_factors = len(fac_cols)

# 按 sqrt(n) 决定网格列数
n_cols = int(np.ceil(np.sqrt(n_factors)))
n_rows = int(np.ceil(n_factors / n_cols))

x_gap = 5.0    # 因子之间的水平间距
y_gap = 4.0    # 因子之间的垂直间距

for idx, f in enumerate(fac_cols):
    row = idx // n_cols
    col = idx % n_cols
    x_center = col * x_gap
    y_center = -row * y_gap
    pos[f] = (x_center, y_center)

    # 找该因子对应的主题
    themes_of_f = [t for t in themes_sel if max_factor_sel.loc[t] == f]
    k = len(themes_of_f)
    if k == 0:
        continue

    # ---------- 2) 主题围绕因子呈小星团 ----------
    radius = 2.0
    if k == 1:
        angles = [np.pi / 2]   # 只有一个主题时，放在因子正上方
    else:
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False)

    for ang, t in zip(angles, themes_of_f):
        tx = x_center + radius * np.cos(ang)
        ty = y_center + radius * np.sin(ang)
        pos[t] = (tx, ty)

# ---------- 3) 绘图 ----------
# 画布大小根据行列自适应，方便做论文 6 英寸宽左右的图
fig_w = max(8, n_cols * 3)
fig_h = max(6, n_rows * 3)
plt.figure(figsize=(fig_w, fig_h))

factor_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "factor"]
theme_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "theme"]

# 主题节点大小按载荷缩放（载荷越大点越大）
theme_sizes = [300 + 800 * G.nodes[n]["loading"] for n in theme_nodes]

# 因子节点
nx.draw_networkx_nodes(
    G, pos,
    nodelist=factor_nodes,
    node_color="#E64B35",   # 深红
    node_size=900,
    alpha=0.95,
    label="因子"
)

# 主题节点
nx.draw_networkx_nodes(
    G, pos,
    nodelist=theme_nodes,
    node_color="#8DC3FF",   # 淡蓝
    node_size=theme_sizes,
    alpha=0.95,
    label="主题"
)

# 边：线宽根据载荷大小
edge_widths = [G[u][v]["weight"] * 2.5 for u, v in G.edges()]
nx.draw_networkx_edges(
    G, pos,
    width=edge_widths,
    alpha=0.6,
    edge_color="#555555"
)

# 标签
labels = {n: n for n in G.nodes()}
nx.draw_networkx_labels(
    G, pos,
    labels=labels,
    font_size=8
)

plt.title("因子–主题网络图", fontsize=14)
plt.axis("off")
plt.tight_layout()

pdf_path = os.path.join(out_dir, "3.theme_network.pdf")
plt.savefig(pdf_path)
plt.close()

