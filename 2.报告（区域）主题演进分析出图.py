# -*- coding: utf-8 -*-
"""
2.（区域）主题演进分析（HanLP + KeyBERT + 教育学主题优化）

功能：
1）读取 WoS 全文本（keti_wos.txt）
2）HanLP 分词，结合教育学词根构造候选主题
3）KeyBERT（SentenceTransformer + GPU）提取教育学主题词
4）生成：
   - 标准化教育学主题词词云 PNG（6 英寸宽，论文可用）
   - 主题演进图 HTML（横线 + 气泡，按 L3 标准主题展示）
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import plotly.graph_objects as go
import metaknowledge as mk

# ================================
#   Step 1: 读取 WoS 数据 → df
# ================================

wos_file = r"D:\教师发展样态识别与评估\keti_wos.txt"
RC = mk.RecordCollection(wos_file)

rows = []
for R in RC:
    title = R.get("title", None)     # 标题 TI
    so = R.get("journal", None)      # 期刊 / 单位 SO
    year = R.get("year", None)       # 年份 PY

    authors = getattr(R, "authors", [])
    if authors is None:
        authors = []
    authors_list = [str(a).strip() for a in authors if str(a).strip() != ""]

    address = R.get("address", None)

    rows.append({
        "PY": year,
        "SO": so,
        "TI": title,
        "AU_list": authors_list,
        "AU": "; ".join(authors_list),
        "AD": address,
    })

df = pd.DataFrame(rows)
df["PY"] = pd.to_numeric(df["PY"], errors="coerce")

# ================================
#   Step 2: HanLP 分词
# ================================

import hanlp
from hanlp.pretrained import tok

tokenizer = hanlp.load(tok.UD_TOK_MMINILMV2L6)

# ================================
#   Step 3: 停用词 + 教育学候选短语构造
# ================================

# 1）结构性停用词：语法/修辞性词
struct_stopwords = {
    "研究", "探究", "分析", "浅析", "初探", "实践", "案例",
    "模式", "策略", "路径", "构建", "探索", "设计", "发展",
    "优化", "提升", "提高", "促进", "对策", "思考", "问题",
    "意义", "影响", "作用",
    "的", "和", "与", "及", "在", "中", "对", "从", "关于",
    "基于", "一种", "几个", "之", "——",
}

# 2）教育学“尾缀”——裁掉短语末尾修饰词
theme_suffixes = (
    "研究", "探究", "实践", "案例", "路径", "策略", "模式",
    "方法", "途径", "方案", "分析", "初探", "尝试", "探索"
)

# 3）教育学“词根”
edu_roots = [
    "教育", "教学", "课堂", "课程", "学习", "素养", "能力", "评价",
    "管理", "德育", "心理", "健康", "家校", "家园", "共育",
    "阅读", "写作", "写字", "表达", "思维", "探究", "合作",
    "自主", "创新", "劳动", "信息化", "数字化", "融合",
    "项目化", "游戏化", "情境", "翻转课堂", "课后服务", "校本",
    "作业", "减负", "双减", "师资", "教师", "教研",
    "核心素养", "课程思政", "综合实践", "职业体验"
]

# 4）优先保留的大背景主题
extra_keep = {"双减", "互联网", "互联网+", "新课标", "新课程标准", "核心素养"}

# 5）不希望出现的“活动类/口号类”主题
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
    for root in edu_roots:
        if root in phrase:
            return True
    return False


def normalize_theme(phrase: str) -> str:
    phrase = phrase.strip()
    for suf in theme_suffixes:
        if phrase.endswith(suf) and len(phrase) > len(suf) + 1:
            phrase = phrase[: -len(suf)]
            break
    return phrase.strip("、，。・ ")


def tokenize_title_hanlp(title, min_len: int = 2):
    if title is None or (isinstance(title, float) and pd.isna(title)):
        return []
    s = str(title).strip()
    if s == "":
        return []

    tokens = tokenizer(s)
    cleaned = []
    for tok in tokens:
        tok = tok.strip()
        if tok == "":
            continue
        if re.fullmatch(r"[\W_]+", tok):
            continue
        if re.fullmatch(r"\d+", tok):
            continue
        if tok in struct_stopwords:
            continue
        if len(tok) < min_len:
            continue
        cleaned.append(tok)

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

    # 3-gram（可选）
    for i in range(len(tokens) - 2):
        phrase = tokens[i] + tokens[i + 1] + tokens[i + 2]
        if 4 <= len(phrase) <= 9 and is_edu_theme(phrase):
            cand.add(normalize_theme(phrase))

    # 去掉不想要的活动类主题
    cand = {c for c in cand if c not in activity_filter and len(c) >= 2}

    return list(cand)


# ================================
#   Step 3.5: 初始化 KeyBERT（GPU）
# ================================
from sentence_transformers import SentenceTransformer
from keybert import KeyBERT

embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2",
    device="cuda"    # 如遇问题可改为 "cpu"
)
kw_model = KeyBERT(embedding_model)

# ================================
#   Step 4: 教育学主题 × 年份 表
# ================================

records = []
TOP_KW_PER_TITLE = 3

for _, row in df.iterrows():
    year = row["PY"]
    if pd.isna(year):
        continue
    title = row["TI"]
    if not title:
        continue

    tokens = tokenize_title_hanlp(title, min_len=2)
    if not tokens:
        continue

    candidates = build_candidates_edu(tokens)
    if not candidates:
        continue

    try:
        keywords_scores = kw_model.extract_keywords(
            str(title),
            candidates=candidates,
            keyphrase_ngram_range=(1, 3),
            stop_words=None,
            top_n=min(TOP_KW_PER_TITLE, len(candidates)),
            use_mmr=True,
            diversity=0.5,
        )
    except Exception:
        continue

    for kw, score in keywords_scores:
        kw = normalize_theme(kw)
        if not kw:
            continue
        if kw in activity_filter:
            continue
        records.append({
            "keyword": kw,
            "PY": int(year),
            "score": float(score),
        })

if not records:
    kw_year_df = pd.DataFrame(columns=["keyword", "PY", "freq", "mean_score"])
    kw_total_df = pd.DataFrame(columns=["keyword", "total_freq"])
else:
    kw_year_df = (
        pd.DataFrame(records)
        .groupby(["keyword", "PY"])
        .agg(
            freq=("keyword", "size"),
            mean_score=("score", "mean")
        )
        .reset_index()
    )

    kw_total_df = (
        kw_year_df
        .groupby("keyword")
        .agg(
            total_freq=("freq", "sum"),
            total_score=("mean_score", "sum")
        )
        .reset_index()
    )

    # 为每个主题计算“包含多少教育学词根”
    def root_score(theme):
        return sum(1 for r in edu_roots if r in theme)

    kw_total_df["edu_score"] = kw_total_df["keyword"].apply(root_score)

    kw_total_df = kw_total_df.sort_values(
        ["edu_score", "total_freq", "total_score"],
        ascending=[False, False, False]
    )

# ================================
#   Step 4.5: 教育学主题自动映射（keyword → L1/L2/L3）
# ================================

THEME_RULES = [
    # —— 课程与教学论 —— #
    {
        "contains": ["小组合作学习", "合作学习", "学习小组"],
        "L1": "课程与教学论",
        "L2": "学习方式变革",
        "L3": "小组合作学习",
    },
    {
        "contains": ["项目化学习", "项目化", "项目学习", "项目式学习", "项目式教学"],
        "L1": "课程与教学论",
        "L2": "学习方式变革",
        "L3": "项目化学习",
    },
    {
        "contains": ["探究学习", "探究式学习", "探究式教学"],
        "L1": "课程与教学论",
        "L2": "学习方式变革",
        "L3": "探究学习",
    },
    {
        "contains": ["自主学习", "自主管理"],
        "L1": "课程与教学论",
        "L2": "学习方式变革",
        "L3": "自主学习",
    },
    {
        "contains": ["核心素养"],
        "L1": "课程与教学论",
        "L2": "核心素养与关键能力",
        "L3": "核心素养",
    },
    {
        "contains": ["班本课程"],
        "L1": "课程与教学论",
        "L2": "课程改革与课程建设",
        "L3": "班本课程",
    },
    {
        "contains": ["课堂管理", "班级管理"],
        "L1": "课程与教学论",
        "L2": "课堂管理与课堂生态",
        "L3": "课堂管理",
    },
    {
        "contains": ["阅读教学", "阅读指导", "分级阅读", "整本书阅读"],
        "L1": "课程与教学论",
        "L2": "学科教学",
        "L3": "阅读教学",
    },
    {
        "contains": ["写作教学", "写字教学", "写作能力"],
        "L1": "课程与教学论",
        "L2": "学科教学",
        "L3": "写作教学",
    },

    # —— 教育技术与数字化转型 —— #
    {
        "contains": ["互联网＋", "互联网+", "“互联网+”"],
        "L1": "教育技术与数字化转型",
        "L2": "教育数字化与互联网+教育",
        "L3": "互联网+教育",
    },
    {
        "contains": ["互联网", "网络教学", "网络课堂"],
        "L1": "教育技术与数字化转型",
        "L2": "教育数字化与互联网+教育",
        "L3": "互联网+教育",
    },
    {
        "contains": ["信息化教学", "教育信息化", "信息技术融合", "技术融合"],
        "L1": "教育技术与数字化转型",
        "L2": "信息化教学与技术融合",
        "L3": "信息化教学",
    },
    {
        "contains": ["数字化", "数字资源", "数字教材"],
        "L1": "教育技术与数字化转型",
        "L2": "教育数字化转型",
        "L3": "教育数字化",
    },
    {
        "contains": ["智慧课堂", "智慧教室"],
        "L1": "教育技术与数字化转型",
        "L2": "智慧教育",
        "L3": "智慧课堂",
    },
    {
        "contains": ["混合学习", "混合式教学", "线上线下融合", "双线融合"],
        "L1": "教育技术与数字化转型",
        "L2": "混合式学习",
        "L3": "混合式教学",
    },
    {
        "contains": ["翻转课堂"],
        "L1": "教育技术与数字化转型",
        "L2": "翻转课堂",
        "L3": "翻转课堂",
    },

    # —— 教师教育与教师发展 —— #
    {
        "contains": ["教师发展", "教师专业发展"],
        "L1": "教师教育与教师发展",
        "L2": "教师专业发展",
        "L3": "教师专业发展",
    },
    {
        "contains": ["教师数字素养", "教师信息素养", "教师技术素养"],
        "L1": "教师教育与教师发展",
        "L2": "教师数字素养",
        "L3": "教师数字素养",
    },
    {
        "contains": ["课堂领导力", "教师领导力"],
        "L1": "教师教育与教师发展",
        "L2": "教师课堂领导力",
        "L3": "教师课堂领导力",
    },

    # —— 教育评价与质量监测 —— #
    {
        "contains": ["教学评价", "评价改革", "学业评价"],
        "L1": "教育评价与质量监测",
        "L2": "教学评价改革",
        "L3": "教学评价",
    },
    {
        "contains": ["作业管理", "作业设计", "作业优化"],
        "L1": "教育评价与质量监测",
        "L2": "作业设计与管理",
        "L3": "作业管理",
    },
    {
        "contains": ["课堂观察", "课堂诊断"],
        "L1": "教育评价与质量监测",
        "L2": "课堂观察与教学诊断",
        "L3": "课堂观察",
    },

    # —— 基础教育（含“双减”） —— #
    {
        "contains": ["双减", "减负增效", "减负提质", "减负"],
        "L1": "基础教育",
        "L2": "双减与作业负担治理",
        "L3": "双减",
    },
    {
        "contains": ["课后服务", "托管服务"],
        "L1": "基础教育",
        "L2": "课后服务",
        "L3": "课后服务",
    },

    # —— 家庭教育与社会教育 —— #
    {
        "contains": ["家校共育", "家校携手", "家校合作"],
        "L1": "家庭教育与社会教育",
        "L2": "家校共育",
        "L3": "家校共育",
    },
    {
        "contains": ["家庭教育指导", "家庭教育", "家长学校"],
        "L1": "家庭教育与社会教育",
        "L2": "家庭教育指导",
        "L3": "家庭教育指导",
    },

    # —— 心理发展与德育 —— #
    {
        "contains": ["健康成长", "心理健康", "心理辅导"],
        "L1": "心理发展与健康教育",
        "L2": "心理健康教育",
        "L3": "心理健康教育",
    },
    {
        "contains": ["劳动教育", "劳动实践"],
        "L1": "德育",
        "L2": "劳动教育",
        "L3": "劳动教育",
    },
]


def map_keyword_to_theme(kw: str):
    """根据包含规则，将自由关键词映射到(一级, 二级, 三级)主题。
    未命中规则时，根据简单的语义词根做兜底归类。
    """
    if not isinstance(kw, str):
        return ("其他", "其他", kw)

    s = kw.strip()

    # 先用规则表精确 / 模糊匹配
    for rule in THEME_RULES:
        if any(pat in s for pat in rule["contains"]):
            return (rule["L1"], rule["L2"], rule["L3"])

    # —— 兜底规则：根据常见词根做粗分类 —— #
    # 课程与教学
    if any(root in s for root in ["课堂", "课程", "教学", "学科", "课堂活动"]):
        return ("课程与教学论", "课程与教学一般主题", s)

    # 教育技术
    if any(root in s for root in ["信息化", "数字化", "网络", "线上", "平台", "智慧"]):
        return ("教育技术与数字化转型", "教育技术一般主题", s)

    # 教师发展
    if any(root in s for root in ["教师", "班主任", "教研", "师德"]):
        return ("教师教育与教师发展", "教师教育一般主题", s)

    # 心理 / 德育
    if any(root in s for root in ["心理", "品格", "德育", "价值观", "健康成长"]):
        return ("心理发展与健康教育", "心理与德育一般主题", s)

    # 家庭教育
    if any(root in s for root in ["家庭", "家校", "家长"]):
        return ("家庭教育与社会教育", "家庭教育一般主题", s)

    # 基础教育 / 双减相关
    if any(root in s for root in ["作业", "减负", "课后服务", "义务教育"]):
        return ("基础教育", "基础教育一般主题", s)

    # 实在匹配不到的，统一归为“其他”
    return ("其他", "其他", s)


# 将映射结果写回 kw_total_df / kw_year_df
if not kw_total_df.empty:
    mapped_total = kw_total_df["keyword"].apply(map_keyword_to_theme)
    kw_total_df[["L1_theme", "L2_theme", "L3_theme"]] = pd.DataFrame(
        mapped_total.tolist(), index=kw_total_df.index
    )

if not kw_year_df.empty:
    mapped_year = kw_year_df["keyword"].apply(map_keyword_to_theme)
    kw_year_df[["L1_theme", "L2_theme", "L3_theme"]] = pd.DataFrame(
        mapped_year.tolist(), index=kw_year_df.index
    )

# ================================
#   Step 5: 仅用于可视化的进一步过滤
# ================================

generic_keywords_for_plot = {
    # 如需进一步过滤，可在此添加
}

kw_total_plot = kw_total_df[~kw_total_df["keyword"].isin(generic_keywords_for_plot)].copy()
kw_year_plot = kw_year_df[~kw_year_df["keyword"].isin(generic_keywords_for_plot)].copy()

# ================================
#   Step 6: 词云 PNG（6 英寸宽）——按标准 L3 主题聚合
# ================================

out_dir = r"D:\教师发展样态识别与评估"
os.makedirs(out_dir, exist_ok=True)

TOP_N = 200

# 按 L3 标准主题聚合频次，避免同类主题被拆散
wc_df = (
    kw_total_plot
    .groupby("L3_theme", dropna=False)
    .agg(
        total_freq=("total_freq", "sum"),
        edu_score=("edu_score", "max")
    )
    .reset_index()
)

wc_df = wc_df.sort_values(
    ["edu_score", "total_freq"],
    ascending=[False, False]
).head(TOP_N)

freq_dict = dict(zip(wc_df["L3_theme"], wc_df["total_freq"]))
font_path = r"C:\Windows\Fonts\simhei.ttf"  # 如无此字体，可改为 msyh.ttc 等

wc = WordCloud(
    font_path=font_path,
    width=1800,
    height=1200,
    background_color="white",
    max_words=TOP_N,
    prefer_horizontal=0.9,
    collocations=False,
    random_state=42
).generate_from_frequencies(freq_dict)

plt.figure(figsize=(6, 4), dpi=300)
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()

out_wordcloud_pdf = os.path.join(out_dir, "word_cloud.pdf")
plt.savefig(out_wordcloud_pdf, bbox_inches="tight", dpi=300, format="pdf")
plt.close()


# ================================
#   Step 7: 主题演进图（横线 + 气泡 → HTML）
#   使用 L2 标准主题绘制演进，颜色编码按 L1_theme
# ================================

TOP_K = 500
ROW_SPACING = 1.5   # 控制行间距（建议 3~5）

# 先在年度层面按 L1_theme + L2_theme 聚合频次
evo_df_base = (
    kw_year_plot
        .groupby(["L1_theme", "L2_theme", "PY"], dropna=False)
        .agg(freq=("freq", "sum"))
        .reset_index()
)

# 选出总频次最高的 TOP_K 个 L2 主题
top_l2_themes = (
    evo_df_base
        .groupby("L2_theme")["freq"]
        .sum()
        .sort_values(ascending=False)
        .head(TOP_K)
        .index
        .tolist()
)

# 仅保留这些 L2 主题用于绘图
evo_df = evo_df_base[evo_df_base["L2_theme"].isin(top_l2_themes)].copy()
evo_df = evo_df.sort_values(["L2_theme", "PY"])

# 为每个 L2 主题分配一个 y 轴位置（乘以 ROW_SPACING 控制行距）
unique_themes = list(dict.fromkeys(evo_df["L2_theme"].tolist()))
y_pos_map = {th: i * ROW_SPACING for i, th in enumerate(unique_themes)}
evo_df["y"] = evo_df["L2_theme"].map(y_pos_map)

# 根据频次缩放气泡大小
fmin = evo_df["freq"].min()
fmax = evo_df["freq"].max()
size_min, size_max = 8, 40

def scale_marker(freq):
    if fmax == fmin:
        return (size_min + size_max) / 2
    return size_min + (freq - fmin) / (fmax - fmin) * (size_max - size_min)

evo_df["marker_size"] = evo_df["freq"].apply(scale_marker)

# 一组固定的一级主题配色（可根据需要微调）
L1_COLOR_MAP = {
    "课程与教学论":           "rgba(228,26,28,0.8)",   # 红
    "教育技术与数字化转型":   "rgba(55,126,184,0.8)",  # 蓝
    "教师教育与教师发展":     "rgba(77,175,74,0.8)",   # 绿
    "教育评价与质量监测":     "rgba(152,78,163,0.8)",  # 紫
    "基础教育":               "rgba(255,127,0,0.8)",   # 橙
    "家庭教育与社会教育":     "rgba(166,86,40,0.8)",   # 棕
    "心理发展与健康教育":     "rgba(247,129,191,0.8)", # 粉
    "德育":                   "rgba(153,153,153,0.8)", # 灰
}

def get_l1_color(l1):
    return L1_COLOR_MAP.get(l1, "rgba(80,80,80,0.7)")  # 兜底颜色

# 绘图
fig_evo = go.Figure()

# 1）先画横线（每个 L2 主题一条时间轴，颜色统一为灰色）
for th, group in evo_df.groupby("L2_theme"):
    y = y_pos_map[th]
    years = sorted(group["PY"].tolist())
    if not years:
        continue
    fig_evo.add_shape(
        type="line",
        x0=min(years),
        x1=max(years),
        y0=y,
        y1=y,
        line=dict(color="rgba(150,150,150,0.4)", width=2),
        layer="below",
    )

# 2）再画气泡（颜色按 L1_theme 编码）
#   这里以 L2_theme 分 trace，但颜色取该组对应的 L1_theme
for (l1, l2), group in evo_df.groupby(["L1_theme", "L2_theme"]):
    y = y_pos_map[l2]
    color = get_l1_color(l1)
    fig_evo.add_trace(
        go.Scatter(
            x=group["PY"],
            y=[y] * len(group),
            mode="markers",
            name=l1,  # 图例显示一级主题
            marker=dict(
                size=group["marker_size"],
                color=color,
                line=dict(width=0),
            ),
            hovertemplate=(
                "一级主题：%{customdata[1]}<br>"
                "二级主题：%{customdata[0]}<br>"
                "年份：%{x}<br>"
                "频次：%{customdata[2]}<extra></extra>"
            ),
            customdata=list(zip(group["L2_theme"], group["L1_theme"], group["freq"])),
            showlegend=True,
        )
    )

# 自动计算高度：随主题数和行距变化
auto_height = max(800, 50 * ROW_SPACING + len(unique_themes) * ROW_SPACING * 12)

fig_evo.update_layout(
    title="区域课题二级主题演进图",
    width=1800,
    height=auto_height,
    plot_bgcolor="white",
    paper_bgcolor="white",
    xaxis=dict(
        title="Year",
        tickmode="linear",
        dtick=1,
        linecolor="black",
        gridcolor="lightgray",
    ),
    yaxis=dict(
        title="Standard Theme (L2)",
        tickmode="array",
        tickvals=list(y_pos_map.values()),
        ticktext=list(y_pos_map.keys()),
        linecolor="black",
        gridcolor="lightgray",
        tickfont=dict(size=18),
    ),
    margin=dict(l=260, r=20, t=60, b=60),
    showlegend=False
)

out_evo_pdf = os.path.join(out_dir, "themes_over_time.pdf")
fig_evo.write_image(out_evo_pdf, format="pdf")
