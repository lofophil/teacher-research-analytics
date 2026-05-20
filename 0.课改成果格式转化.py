import pandas as pd

input_excel = r"D:\教师发展样态识别与评估\科研数据\课改总表.xlsx"
xls = pd.ExcelFile(input_excel)

all_df_list = []

for sheet in xls.sheet_names:
    df = pd.read_excel(input_excel, sheet_name=sheet)

    all_df_list.append(df)

merged_df = pd.concat(all_df_list, ignore_index=True)

import numpy as np
import regex as re
import textwrap


# =============================
# 工具函数
# =============================

def split_multi(x):
    """
    拆分多值字段：用 ;；、，, | 换行 等分隔
    """
    if pd.isna(x) or x is None:
        return []
    parts = re.split(r"[;；、，,\|\n]+", str(x))
    parts = [p.strip() for p in parts if p.strip() != ""]
    return parts


def indent_text(s, width=70):
    """
    模拟 R 的 str_wrap：长标题换行，并在续行前加 3 个空格
    """
    if pd.isna(s) or str(s).strip() == "":
        return ""
    s = re.sub(r"[\r\n]+", " ", str(s))
    wrapped = textwrap.fill(s, width=width)
    lines = wrapped.split("\n")
    return lines[0] + "".join("\n   " + l for l in lines[1:])


def clean_author_name(name):
    """
    清洗作者姓名：
    - 去掉括号
    - 去掉前后空格
    - 过滤掉没有任何汉字的条目（如 (jykxghb)）
    """
    if pd.isna(name):
        return None
    s = str(name).strip()
    if s == "":
        return None
    # 去掉中英文括号
    s = re.sub(r"[()（）]", "", s).strip()
    if s == "":
        return None
    # 如果没有任何汉字，则丢弃（例如纯英文代码）
    if not re.search(r"\p{Han}", s):
        return None
    return s


# =============================
# 1. 读取数据
# =============================

# 改成你的文件名
input_file = "成果作品表.xlsx"
df = merged_df

# =============================
# 2. 字段映射：按你给的规则
# =============================

# 生成一个 mapping DataFrame，便于后面 apply
df_map = pd.DataFrame({
    "TI": df.get("作品名称", ""),
    "SO": df.get("作者单位", ""),
    "SC": df.get("项目", ""),
    "PU": df.get("区县", ""),
    "PY": df.get("年份", ""),
})

# 作者列：作者1~作者10 + 作者
author_cols = [f"作者{i}" for i in range(1, 11)] + ["作者"]
author_cols = [c for c in author_cols if c in df.columns]

df_authors = df[author_cols].copy()

# 每条记录生成一个作者列表
def collect_authors(row):
    names = []
    for col in author_cols:
        val = row[col]
        # 支持一个单元格里多个名字（分号、逗号等）
        for n in split_multi(val):
            n_clean = clean_author_name(n)
            if n_clean is not None:
                names.append(n_clean)
    # 去重（保持顺序）
    seen = set()
    unique_names = []
    for n in names:
        if n not in seen:
            seen.add(n)
            unique_names.append(n)
    return unique_names


df_map["AU_list"] = df_authors.apply(collect_authors, axis=1)

# 生成 UT：按行号保证唯一（不删任何行）
df_map["rowid"] = np.arange(1, len(df_map) + 1)
df_map["UT"] = df_map["rowid"].map(lambda x: f"REC-{x:05d}")

# =============================
# 3. WoS 字段全集
# =============================

wos_fields = [
    "PT", "AU", "AF", "TI", "SO", "LA", "DT", "DE", "ID", "AB", "C1", "RP", "EM",
    "FU", "FX", "CR", "NR", "TC", "Z9", "UT", "PM", "DI", "EA", "PY", "VL", "IS",
    "BP", "EP", "PD", "PG", "WC", "SC", "GA", "PU", "PI", "PA", "SN", "J9", "JI",
    "PN", "BN"
]


# =============================
# 4. 单条记录格式化为 WoS 文本
# =============================

def format_record(row):
    vals = {k: "" for k in wos_fields}

    # TI（标题）
    vals["TI"] = indent_text(row["TI"])

    # SO（期刊/单位）
    so = "" if pd.isna(row["SO"]) else str(row["SO"]).strip()
    vals["SO"] = so
    vals["J9"] = so
    vals["JI"] = so

    # SC（项目 -> Research Areas）
    vals["SC"] = row["SC"] if not pd.isna(row["SC"]) else ""

    # PU（Publisher -> 区县）
    vals["PU"] = row["PU"] if not pd.isna(row["PU"]) else ""

    # PY（Year：提取 4 位数字）
    py_raw = "" if pd.isna(row["PY"]) else str(row["PY"])
    m = re.findall(r"\d{4}", py_raw)
    vals["PY"] = m[0] if m else ""

    # AU / AF（作者列表）
    au_list = row["AU_list"] if isinstance(row["AU_list"], list) else []
    vals["AU"] = au_list
    vals["AF"] = au_list

    # UT
    vals["UT"] = row["UT"]

    # 其他字段可以留空

    # ===== 写出为 WoS 文本 =====
    lines = []
    for tag in wos_fields:
        v = vals[tag]

        # 多值字段
        if tag in ["AU", "AF", "WC", "C1", "SC"]:
            if isinstance(v, list):
                if len(v) == 0:
                    lines.append(f"{tag} \n")
                else:
                    lines.append(f"{tag} {v[0]}\n")
                    for x in v[1:]:
                        lines.append(f"   {x}\n")
            else:
                s = "" if pd.isna(v) else str(v)
                lines.append(f"{tag} {s}\n")

        # 需要换行缩进的长文本（这里主要是 TI）
        elif tag in ["TI", "AB", "FX"]:
            s = "" if pd.isna(v) else str(v)
            if s == "":
                lines.append(f"{tag} \n")
            else:
                parts = s.split("\n")
                lines.append(f"{tag} {parts[0]}\n")
                for x in parts[1:]:
                    lines.append(f"   {x}\n")

        # 其他单值字段
        else:
            s = "" if pd.isna(v) else str(v)
            lines.append(f"{tag} {s}\n")

    lines.append("ER\n\n")
    return "".join(lines)


# =============================
# 5. 写出完整 WoS 文件
# =============================

header = "FN Thomson Reuters Web of Science\nVR 1.0\n\n"
footer = "EF\n"

records_txt = "".join(df_map.apply(format_record, axis=1))
output_txt = header + records_txt + footer

output_file = "kegai_wos.txt"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(output_txt)

print("已生成：", output_file)
print("记录条数：", len(df_map))




