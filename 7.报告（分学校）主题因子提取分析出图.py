# -*- coding: utf-8 -*-
"""
按【学校/单位】分组：
- 使用 HanLP 从 WoS 全文本的【中文标题】中提取教育类主题词，
- 对每个学校构造 文献×主题 矩阵，并做因子分析（Factor Analysis），
- 为每个学校绘制因子载荷热力图 factor_heatmap 和 因子–主题网络图 theme_network。

注意：
1) 这里使用 metaknowledge 直接读取 WoS 全文本中的字段：
   - SO: 单位/学校（你在生成 keti_wos.txt 时已经映射为单位）
   - TI: 标题（中文标题）
2) 每个学校单独做一次 KMO/因子分析/制图。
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
import metaknowledge as mk
import matplotlib.colors as mcolors

# =============================== #
# 0. 路径设置
# =============================== #

wos_txt_path = r"D:\教师发展样态识别与评估\keti_wos.txt"  # ← 按你的实际路径
base_out_dir = r"D:\教师发展样态识别与评估\（静态图）分学校主题因子分析报告图"
os.makedirs(base_out_dir, exist_ok=True)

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


def safe_filename(name: str) -> str:
    """把学校名称转成安全的文件名"""
    s = re.sub(r"[\\/:*?\"<>|]", "_", str(name))
    return s


# ================= 2. 使用 metaknowledge 读取 WoS：SO + TI =================

def read_wos_SO_TI(txt_path: str) -> pd.DataFrame:
    """
    使用 metaknowledge 读取 WoS 全文本，
    提取 SO（单位/学校）和 TI（标题）。
    """
    RC = mk.RecordCollection(txt_path)

    def safe_get(rec, key, default=""):
        try:
            return rec[key]
        except Exception:
            return default

    rows = []
    for rec in RC:
        so = safe_get(rec, "SO")
        ti = safe_get(rec, "TI")
        rows.append({
            "SO": so,
            "TI": ti,
        })
    df = pd.DataFrame(rows)
    # 只保留有学校名 + 有标题的记录
    df["SO"] = df["SO"].fillna("").astype(str).str.strip()
    df["TI"] = df["TI"].fillna("").astype(str).str.strip()
    df = df[(df["SO"] != "") & (df["TI"] != "")]
    return df


# ================= 3. 对单个学校做因子分析 + 出图 =================

def run_factor_for_one_school(school_name: str,
                              titles: list[str],
                              out_dir: str):
    """
    对单个学校的所有标题做：
    - 分词 + 教育主题候选
    - 文献×主题 矩阵
    - KMO / Bartlett
    - 因子分析
    - 因子载荷热力图
    - 因子–主题网络图
    """
    print(f"\n==== 学校：{school_name} | 文献数：{len(titles)} ====")

    if len(titles) < 8:
        print("  [跳过] 文献数 < 8，样本偏少，不做因子分析。")
        return

    # HanLP 分词 & 主题候选
    all_tokens = [tokenize_title_hanlp(t) for t in titles]
    all_candidates = [build_candidates_edu(toks) for toks in all_tokens]

    # 构造词表
    all_terms_flat = []
    for cand_list in all_candidates:
        all_terms_flat.extend(cand_list)

    term_counts = Counter(all_terms_flat)

    # ========= 调整 1：减小频次阈值为 2，尽量多提取主题词 =========
    MIN_FREQ = 2
    MAX_VARS = 200

    freq_items = [(t, c) for t, c in term_counts.items() if c >= MIN_FREQ]
    if not freq_items:
        print("  [跳过] 所有主题词频次都过低（<2），不适合做因子分析。")
        return

    freq_items_sorted = sorted(freq_items, key=lambda x: x[1], reverse=True)
    top_terms = [t for t, c in freq_items_sorted[:MAX_VARS]]
    vocab = sorted(top_terms)

    if len(vocab) < 5:
        print(f"  [跳过] 主题数 {len(vocab)} < 5，不适合做因子分析。")
        return

    # 文献×主题 矩阵（0/1）
    rows = []
    for cand_list in all_candidates:
        theme_set = set(cand_list)
        row = [1 if term in theme_set else 0 for term in vocab]
        rows.append(row)

    doc_ids = [f"DOC_{i+1:04d}" for i in range(len(titles))]
    X = pd.DataFrame(rows, index=doc_ids, columns=vocab)

    # 删除全 0 行/列
    row_nonzero_mask = (X.sum(axis=1) > 0)
    X_rows_kept = X.loc[row_nonzero_mask, :]

    if X_rows_kept.shape[0] < 8:
        print("  [跳过] 有效文献（含主题）数量 < 8，不做因子分析。")
        return

    non_zero_cols = X_rows_kept.columns[(X_rows_kept != 0).any(axis=0)]
    X_use = X_rows_kept[non_zero_cols]

    if X_use.shape[1] < 5:
        print("  [跳过] 有效主题数 < 5，不做因子分析。")
        return

    # ========== 4. KMO & Bartlett ==========
    try:
        print("  >>> 计算 KMO / Bartlett ...")
        kmo_all, kmo_model = calculate_kmo(X_use)
        chi_square_value, p_value = calculate_bartlett_sphericity(X_use)
        print(f"  KMO：{kmo_model:.3f} ；Bartlett χ² = {chi_square_value:.2f}, p = {p_value:.4g}")
    except Exception as e:
        print("  [跳过] KMO 或 Bartlett 计算失败：", e)
        return

    if kmo_model < 0.5:
        print("  [提示] KMO < 0.5，因子分析解释力有限，仍尝试拟合，但结果需谨慎解读。")

    # ========== 4.1 去掉高度共线的主题，避免相关矩阵奇异 ==========
    # 这里如果相关矩阵奇异，就逐步删除相关系数绝对值接近 1 的变量
    while True:
        corr = X_use.corr()
        rank = np.linalg.matrix_rank(corr.values)
        nvar = corr.shape[0]
        if rank == nvar:
            break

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
        print(f"  [处理共线] 删除高度相关主题：{col_j} (与 {col_i} 相关={max_corr:.3f})")
        X_use = X_use.drop(columns=[col_j])

        if X_use.shape[1] < 5:
            print("  [跳过] 共线处理后主题数 < 5。")
            return

    # ========== 4.2 特征值与因子数 ==========
    corr = X_use.corr().values
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals_sorted = eigvals[::-1]
    print("  前 10 个特征值：", np.round(eigvals_sorted[:10], 3))

    n_kaiser = int((eigvals_sorted > 1.0).sum())
    # ========= 调整 2：因子个数上限设为 14，不再额外限定为 8 =========
    N_FACTORS = max(2, min(14, n_kaiser))
    # 再保证不超过变量个数
    N_FACTORS = min(N_FACTORS, X_use.shape[1])

    print(f"  拟提取因子数：{N_FACTORS}（Kaiser>1，上限14）")

    # ========== 5. 因子分析 ==========
    try:
        fa = FactorAnalyzer(
            n_factors=N_FACTORS,
            rotation="varimax",
            method="principal",   # 主轴法
        )
        fa.fit(X_use)
    except Exception as e:
        print("  [跳过] 因子分析拟合失败：", e)
        return

    fac_cols = [f"Factor{i+1}" for i in range(N_FACTORS)]
    loadings = pd.DataFrame(
        fa.loadings_,
        index=X_use.columns,
        columns=fac_cols
    )
    loadings["max_loading"] = loadings.abs().max(axis=1)
    loadings["max_factor"] = loadings.abs().idxmax(axis=1)

    # ========== 6.1 因子载荷热力图（6 英寸宽） ==========
    L = loadings[fac_cols].copy()
    # 只保留 |载荷|>=0.40 的主题
    L_use = L[L.abs().max(axis=1) >= 0.40]

    if L_use.empty:
        print("  [提示] 无 |载荷|≥0.40 的主题，不绘制热力图。")
    else:
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "custom_diverging",
            ["#6E91FD", "#FFFFFF", "#F46D43"]
        )

        fig_h = max(4, len(L_use) * 0.28)
        plt.figure(figsize=(10, fig_h))  # 宽度约 6 英寸

        sns.heatmap(
            L_use,
            cmap=cmap,
            center=0,
            linewidths=0.8,
            linecolor='white',
            cbar_kws={'label': '载荷值'},
            annot=False
        )

        plt.title(f"{school_name} 因子载荷热力图", fontsize=12)
        plt.xlabel("因子", fontsize=10)
        plt.ylabel("主题词", fontsize=10)

        # 在热力图上标注数值 + 显著性
        for y in range(L_use.shape[0]):
            for x in range(L_use.shape[1]):
                val = L_use.iloc[y, x]
                if np.isnan(val):
                    continue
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
                    fontsize=6,
                    color='black'
                )

        plt.tight_layout()
        pdf_path = os.path.join(
            out_dir,
            f"{safe_filename(school_name)}_factor_heatmap.pdf"
        )
        plt.savefig(pdf_path, dpi=300)
        plt.close()
        print(f"  [保存] 因子载荷热力图：{pdf_path}")

    # ========== 6.2 因子–主题网络图 ==========
    L_abs = L.abs()
    max_factor = L_abs.idxmax(axis=1)
    max_loading = L_abs.max(axis=1)

    threshold = 0.20
    mask = max_loading >= threshold

    themes_sel = L.index[mask]
    if len(themes_sel) == 0:
        print("  [提示] 无载荷≥0.20 的主题，不绘制网络图。")
        return

    max_factor_sel = max_factor[mask]
    max_loading_sel = max_loading[mask]

    G = nx.Graph()
    # 因子节点
    for f in fac_cols:
        G.add_node(f, bipartite=0, type="factor")

    # 主题节点 + 边
    for topic in themes_sel:
        f = max_factor_sel.loc[topic]
        w = float(max_loading_sel.loc[topic])
        G.add_node(topic, bipartite=1, type="theme", loading=w, factor=f)
        G.add_edge(topic, f, weight=w)

    # 网格布局 + 星状布局
    pos = {}
    n_factors = len(fac_cols)
    n_cols = int(np.ceil(np.sqrt(n_factors)))
    n_rows = int(np.ceil(n_factors / n_cols))
    x_gap = 5.0
    y_gap = 4.0

    for idx, f in enumerate(fac_cols):
        row = idx // n_cols
        col = idx % n_cols
        x_center = col * x_gap
        y_center = -row * y_gap
        pos[f] = (x_center, y_center)

        # 因子对应的主题围成圆
        themes_of_f = [t for t in themes_sel if max_factor_sel.loc[t] == f]
        k = len(themes_of_f)
        if k == 0:
            continue
        radius = 2.0
        if k == 1:
            angles = [np.pi / 2]
        else:
            angles = np.linspace(0, 2 * np.pi, k, endpoint=False)
        for ang, t in zip(angles, themes_of_f):
            tx = x_center + radius * np.cos(ang)
            ty = y_center + radius * np.sin(ang)
            pos[t] = (tx, ty)

    factor_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "factor"]
    theme_nodes = [n for n, d in G.nodes(data=True) if d["type"] == "theme"]
    theme_sizes = [300 + 800 * G.nodes[n]["loading"] for n in theme_nodes]
    edge_widths = [G[u][v]["weight"] * 2.5 for u, v in G.edges()]

    fig_w = 10  # 约 6 英寸宽
    fig_h = max(4, 3 * n_rows)
    plt.figure(figsize=(fig_w, fig_h))

    nx.draw_networkx_nodes(
        G, pos,
        nodelist=factor_nodes,
        node_color="#E64B35",
        node_size=900,
        alpha=0.95,
        label="因子"
    )
    nx.draw_networkx_nodes(
        G, pos,
        nodelist=theme_nodes,
        node_color="#8DC3FF",
        node_size=theme_sizes,
        alpha=0.95,
        label="主题"
    )
    nx.draw_networkx_edges(
        G, pos,
        width=edge_widths,
        alpha=0.6,
        edge_color="#555555"
    )
    labels = {n: n for n in G.nodes()}
    nx.draw_networkx_labels(
        G, pos,
        labels=labels,
        font_size=8
    )

    plt.title(f"{school_name} 因子–主题网络图", fontsize=12)
    plt.axis("off")
    plt.tight_layout()

    pdf_path = os.path.join(
        out_dir,
        f"{safe_filename(school_name)}_theme_network.pdf"
    )
    plt.savefig(pdf_path, dpi=300)
    plt.close()
    print(f"  [保存] 因子–主题网络图：{pdf_path}")


# ================= 4. 主流程：按学校循环 =================

def main():
    df = read_wos_SO_TI(wos_txt_path)
    print("总记录数：", len(df))
    print("不同学校数：", df["SO"].nunique())

    for school, g in df.groupby("SO"):
        # 为每个学校单独建一个子文件夹（也可以直接存在同一目录下）
        school_out_dir = base_out_dir  # 如果想分文件夹，可改为 os.path.join(base_out_dir, safe_filename(school))
        os.makedirs(school_out_dir, exist_ok=True)

        titles = g["TI"].tolist()
        try:
            run_factor_for_one_school(school, titles, school_out_dir)
        except Exception as e:
            print(f"[错误] 学校 {school} 分析过程中出错：{e}")


if __name__ == "__main__":
    main()
