# -*- coding: utf-8 -*-
"""
（按学校）主题演进分析与词云（增强版，全部保存为 HTML）

功能：
1）读取 WoS 全文本（keti_wos.txt）
2）HanLP 分词，去除结构性停用词
3）将分词结果拼接成“空格分隔”的文本，交给 KeyBERT 自动抽取 (1~3)-gram 关键词
4）每篇标题提取 15 个关键词
5）对每个学校（SO）生成：
   - L3 标准主题词云 HTML（内部引用 PNG 图片）
   - L2 主题演进图 HTML（Plotly 交互式页面）
"""

import os
import re
import numpy as np
import pandas as pd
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
    so = R.get("journal", None)      # 期刊 / 单位 SO（你用来当学校字段）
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
#   Step 2: HanLP 分词（仅做基本清洗）
# ================================

import hanlp
from hanlp.pretrained import tok

tokenizer = hanlp.load(tok.UD_TOK_MMINILMV2L6)

# 结构性停用词：语法/修辞性词
struct_stopwords = {
    "研究", "探究", "分析", "浅析", "初探", "实践", "案例",
    "模式", "策略", "路径", "构建", "探索", "设计", "发展",
    "优化", "提升", "提高", "促进", "对策", "思考", "问题",
    "意义", "影响", "作用",
    "的", "和", "与", "及", "在", "中", "对", "从", "关于",
    "基于", "一种", "几个", "之", "——",
}

# 教育学“尾缀”——用于轻度归一化
theme_suffixes = (
    "研究", "探究", "实践", "案例", "路径", "策略", "模式",
    "方法", "途径", "方案", "分析", "初探", "尝试", "探索"
)

# 教育学“词根”（用于打分，不再作为硬过滤）
edu_roots = [
    "教育", "教学", "课堂", "课程", "学习", "素养", "能力", "评价",
    "管理", "德育", "心理", "健康", "家校", "家园", "共育",
    "阅读", "写作", "写字", "表达", "思维", "探究", "合作",
    "自主", "创新", "劳动", "信息化", "数字化", "融合",
    "项目化", "游戏化", "情境", "翻转课堂", "课后服务", "校本",
    "作业", "减负", "双减", "师资", "教师", "教研",
    "核心素养", "课程思政", "综合实践", "职业体验"
]

# 优先保留的大背景主题
extra_keep = {"双减", "互联网", "互联网+", "新课标", "新课程标准", "核心素养"}

# 不希望出现的“活动类/口号类”主题
activity_filter = {
    "诗画融合", "口风琴校本课程", "专递课堂", "空中课堂",
    "阿护", "微笑", "心灵", "幸福种子", "润心工程",
    "特色活动", "主题活动", "情境创设"
}


def normalize_theme(phrase: str) -> str:
    """轻度归一化：去掉常见尾缀、首尾标点"""
    phrase = phrase.strip()
    for suf in theme_suffixes:
        if phrase.endswith(suf) and len(phrase) > len(suf) + 1:
            phrase = phrase[: -len(suf)]
            break
    return phrase.strip("、，。・ ")


def tokenize_title_hanlp(title, min_len: int = 2):
    """用 HanLP 分词，并去掉结构性停用词、纯符号/数字、过短 token"""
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
        # 去掉纯符号
        if re.fullmatch(r"[\W_]+", tok):
            continue
        # 去掉纯数字
        if re.fullmatch(r"\d+", tok):
            continue
        # 去掉结构性停用词
        if tok in struct_stopwords:
            continue
        if len(tok) < min_len:
            continue
        cleaned.append(tok)

    # 保持顺序去重
    return list(dict.fromkeys(cleaned))


# ================================
#   Step 3: 初始化 KeyBERT（GPU）
# ================================

from sentence_transformers import SentenceTransformer
from keybert import KeyBERT

embedding_model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2",
    device="cuda"    # 如遇显存/环境问题，可改为 "cpu"
)
kw_model = KeyBERT(embedding_model)

# ================================
#   Step 4: 教育学主题 × 年份 × 单位 表
#   —— 关键增强：不再用 candidates，直接从“分词文本”抽取 15 个关键词
# ================================

records = []
TOP_KW_PER_TITLE = 15   # ▲ 每篇标题提取 15 个关键词（由原来的 3 提升）

for _, row in df.iterrows():
    year = row["PY"]
    so = row["SO"]
    if pd.isna(year) or pd.isna(so) or not so:
        continue

    title = row["TI"]
    if not title:
        continue

    tokens = tokenize_title_hanlp(title, min_len=2)
    if not tokens:
        continue

    # 将分词结果拼接为空格分隔的“伪英文”文本，让 KeyBERT 用 (1,3)-gram 构造短语
    seg_text = " ".join(tokens)

    try:
        keywords_scores = kw_model.extract_keywords(
            seg_text,
            keyphrase_ngram_range=(1, 3),
            stop_words=None,
            top_n=TOP_KW_PER_TITLE,
            use_mmr=True,
            diversity=0.7,   # 稍微提高多样性
        )
    except Exception:
        continue

    for kw, score in keywords_scores:
        # KeyBERT 返回的短语中间有空格（例如 "课堂 管理"），改回连续中文
        kw = kw.replace(" ", "")
        kw = normalize_theme(kw)
        if not kw:
            continue
        if kw in activity_filter:
            continue
        records.append({
            "SO": str(so),
            "keyword": kw,
            "PY": int(year),
            "score": float(score),
        })

if not records:
    kw_year_df = pd.DataFrame(columns=["SO", "keyword", "PY", "freq", "mean_score"])
    kw_total_df = pd.DataFrame(columns=["keyword", "total_freq", "total_score", "edu_score"])
else:
    # 年度表：保留 SO 维度
    kw_year_df = (
        pd.DataFrame(records)
        .groupby(["SO", "keyword", "PY"])
        .agg(
            freq=("keyword", "size"),
            mean_score=("score", "mean")
        )
        .reset_index()
    )

    # 总表：跨单位汇总，用于计算 edu_score
    kw_total_df = (
        kw_year_df
        .groupby("keyword")
        .agg(
            total_freq=("freq", "sum"),
            total_score=("mean_score", "sum")
        )
        .reset_index()
    )

    # 为每个主题计算“包含多少教育学词根”（用作权重参考）
    def root_score(theme):
        return sum(1 for r in edu_roots if r in theme) + (1 if theme in extra_keep else 0)

    kw_total_df["edu_score"] = kw_total_df["keyword"].apply(root_score)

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

# 把 edu_score 合并到年度表（便于各校词云聚合）
if not kw_year_df.empty and not kw_total_df.empty:
    kw_year_df = kw_year_df.merge(
        kw_total_df[["keyword", "edu_score"]],
        on="keyword",
        how="left"
    )

# ================================
#   Step 5: 仅用于可视化的进一步过滤
# ================================

generic_keywords_for_plot = {
    # 如需进一步过滤，可在此添加，例如： "研究", "实践" ...
}

kw_year_plot = kw_year_df[~kw_year_df["keyword"].isin(generic_keywords_for_plot)].copy()

# ================================
#   Step 6: 按学校生成词云 + 主题演进图（全部为 HTML）
# ================================

base_dir = r"D:\教师发展样态识别与评估\（网页版）分学校主题演进报告图"

wc_out_dir = os.path.join(base_dir, "word_cloud")
evo_out_dir = os.path.join(base_dir, "themes_over_time")
os.makedirs(wc_out_dir, exist_ok=True)
os.makedirs(evo_out_dir, exist_ok=True)

TOP_N_WORDS = 200       # 每校词云最多展示 200 个 L3 主题
TOP_K_L2 = 200          # 每校演进图最多展示 200 个 L2 主题
ROW_SPACING = 1.5       # 主题演进图行距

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


def safe_filename(name: str, max_len: int = 80) -> str:
    """把学校名称转成安全文件名"""
    s = re.sub(r"[^\w\-]+", "_", str(name))
    return s[:max_len].strip("_") or "unknown"


if kw_year_plot.empty:
    print("kw_year_plot 为空，未生成任何学校的图。")
else:
    font_path = r"C:\Windows\Fonts\simhei.ttf"  # 词云中文字体

    schools = sorted(kw_year_plot["SO"].dropna().unique())

    for so in schools:
        sub = kw_year_plot[kw_year_plot["SO"] == so].copy()
        if sub.empty:
            continue

        safe_so = safe_filename(so)

        # -------------------------
        # 6.1 该校词云（PNG + HTML 外壳）
        # -------------------------
        if "L3_theme" not in sub.columns:
            print(f"[WARN] 单位 {so} 缺少 L3_theme，跳过词云。")
        else:
            wc_df = (
                sub
                .groupby("L3_theme", dropna=False)
                .agg(
                    total_freq=("freq", "sum"),
                    edu_score=("edu_score", "max")
                )
                .reset_index()
            )

            if not wc_df.empty:
                wc_df = wc_df.sort_values(
                    ["edu_score", "total_freq"],
                    ascending=[False, False]
                ).head(TOP_N_WORDS)

                freq_dict = dict(zip(wc_df["L3_theme"], wc_df["total_freq"]))

                wc = WordCloud(
                    font_path=font_path,
                    width=1800,
                    height=1200,
                    background_color="white",
                    max_words=TOP_N_WORDS,
                    prefer_horizontal=0.9,
                    collocations=False,
                    random_state=42
                ).generate_from_frequencies(freq_dict)

                png_name = f"word_cloud_{safe_so}.png"
                png_path = os.path.join(wc_out_dir, png_name)
                wc.to_file(png_path)

                # 生成 HTML 外壳，嵌入 PNG
                html_path = os.path.join(wc_out_dir, f"word_cloud_{safe_so}.html")
                html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{so} - 主题词云</title>
    <style>
        body {{
            font-family: "Microsoft YaHei", sans-serif;
            margin: 0;
            padding: 20px;
            background: #fafafa;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: #ffffff;
            box-shadow: 0 0 10px rgba(0,0,0,0.08);
            padding: 20px 20px 40px 20px;
            box-sizing: border-box;
        }}
        h1 {{
            font-size: 24px;
            margin-bottom: 10px;
        }}
        p.desc {{
            color: #666;
            font-size: 14px;
            margin-top: 0;
            margin-bottom: 20px;
        }}
        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 0 auto;
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>{so} — 主题词云（L3 标准主题）</h1>
    <p class="desc">图中词频越高、字号越大。用于展示该单位课题在不同主题上的总体关注度。</p>
    <img src="{png_name}" alt="Word Cloud">
</div>
</body>
</html>
"""
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html_content)

                print(f"[WC] 单位 {so} 词云已导出：{html_path}")
            else:
                print(f"[WC] 单位 {so} 无主题数据，未生成词云。")

        # -------------------------
        # 6.2 该校主题演进图（L2_theme × 年份，Plotly HTML）
        # -------------------------
        evo_df_base = (
            sub
            .groupby(["L1_theme", "L2_theme", "PY"], dropna=False)
            .agg(freq=("freq", "sum"))
            .reset_index()
        )

        if evo_df_base.empty or evo_df_base["freq"].sum() == 0:
            print(f"[EVO] 单位 {so} 无有效主题频次，跳过演进图。")
            continue

        # 该校内部选 TOP_K_L2 个 L2 主题
        top_l2_themes = (
            evo_df_base
            .groupby("L2_theme")["freq"]
            .sum()
            .sort_values(ascending=False)
            .head(TOP_K_L2)
            .index
            .tolist()
        )

        evo_df = evo_df_base[evo_df_base["L2_theme"].isin(top_l2_themes)].copy()
        evo_df = evo_df.sort_values(["L2_theme", "PY"])

        if evo_df.empty:
            print(f"[EVO] 单位 {so} 过滤后无主题，跳过演进图。")
            continue

        unique_themes = list(dict.fromkeys(evo_df["L2_theme"].tolist()))
        y_pos_map = {th: i * ROW_SPACING for i, th in enumerate(unique_themes)}
        evo_df["y"] = evo_df["L2_theme"].map(y_pos_map)

        fmin = evo_df["freq"].min()
        fmax = evo_df["freq"].max()
        size_min, size_max = 8, 40

        def scale_marker(freq):
            if fmax == fmin:
                return (size_min + size_max) / 2
            return size_min + (freq - fmin) / (fmax - fmin) * (size_max - size_min)

        evo_df["marker_size"] = evo_df["freq"].apply(scale_marker)

        fig_evo_school = go.Figure()

        # 横线
        for th, group in evo_df.groupby("L2_theme"):
            y = y_pos_map[th]
            years = sorted(group["PY"].tolist())
            if not years:
                continue
            fig_evo_school.add_shape(
                type="line",
                x0=min(years),
                x1=max(years),
                y0=y,
                y1=y,
                line=dict(color="rgba(150,150,150,0.4)", width=2),
                layer="below",
            )

        # 气泡
        for (l1, l2), group in evo_df.groupby(["L1_theme", "L2_theme"]):
            y = y_pos_map[l2]
            color = get_l1_color(l1)
            fig_evo_school.add_trace(
                go.Scatter(
                    x=group["PY"],
                    y=[y] * len(group),
                    mode="markers",
                    name=l1,
                    marker=dict(
                        size=group["marker_size"],
                        color=color,
                        line=dict(width=0),
                    ),
                    hovertemplate=(
                        "单位：%{customdata[3]}<br>"
                        "一级主题：%{customdata[1]}<br>"
                        "二级主题：%{customdata[0]}<br>"
                        "年份：%{x}<br>"
                        "频次：%{customdata[2]}<extra></extra>"
                    ),
                    customdata=list(
                        zip(group["L2_theme"], group["L1_theme"], group["freq"], [so]*len(group))
                    ),
                    showlegend=True,
                )
            )

        auto_height = max(600, 80 + len(unique_themes) * ROW_SPACING * 18)

        fig_evo_school.update_layout(
            title=f"{so}：课题二级主题演进图",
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
                tickfont=dict(size=14),
            ),
            margin=dict(l=260, r=20, t=60, b=60),
            legend_title_text="一级主题",
        )

        evo_html_path = os.path.join(evo_out_dir, f"themes_over_time_{safe_so}.html")
        # 交互式 HTML（带缩放、悬停）
        fig_evo_school.write_html(evo_html_path, include_plotlyjs="cdn", full_html=True)

        print(f"[EVO] 单位 {so} 的主题演进图已导出：{evo_html_path}")
