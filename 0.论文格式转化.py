import pandas as pd
import numpy as np
import regex as re
import textwrap

# ------------------------------
# 工具函数（完全沿用 keti_wos 风格）
# ------------------------------

def normalize_name(s):
    """模拟 R 的 norm_name：全角转半角、去空白、中点等"""
    if s is None:
        return ""
    s = str(s)

    def full2half(u):
        r = ""
        for c in u:
            code = ord(c)
            if code == 12288:
                code = 32
            elif 65281 <= code <= 65374:
                code -= 65248
            r += chr(code)
        return r

    s = full2half(s)
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[·•．・]", "", s)
    return s.upper()


def split_multi(x):
    """拆分多值字段"""
    if pd.isna(x) or x is None:
        return []
    parts = re.split(r"[;；、，,\|\n]+", str(x))
    parts = [p.strip() for p in parts if p.strip() != ""]
    return parts


def indent_text(s, width=70):
    """自动换行模拟 str_wrap"""
    if pd.isna(s) or str(s).strip() == "":
        return ""
    s = re.sub(r"[\r\n]+", " ", str(s))
    wrapped = textwrap.fill(s, width=width)
    lines = wrapped.split("\n")
    return lines[0] + "".join("\n   " + l for l in lines[1:])

# ------------------------------
# 0. 读取并合并【论文总表】所有工作表
# ------------------------------

input_excel = r"D:\教师发展样态识别与评估\科研数据\论文总表.xlsx"

xls = pd.ExcelFile(input_excel)
all_df_list = []

for sheet in xls.sheet_names:
    print(f"正在读取：{sheet}")
    df_sheet = pd.read_excel(input_excel, sheet_name=sheet)
    all_df_list.append(df_sheet)

df = pd.concat(all_df_list, ignore_index=True)

# 丢掉完全空的行，避免生成空记录
df = df.dropna(how="all").reset_index(drop=True)

# ------------------------------
# 1. 列名标准化并匹配（修正版 find_col）
# ------------------------------

cols_norm = {col: normalize_name(col) for col in df.columns}

def find_col(keyword):
    """
    先精确匹配（完全等于），再模糊匹配（包含）
    避免：find_col("作者") 把“作者单位”匹配成主作者列
    """
    key = normalize_name(keyword)

    # 1) 精确匹配
    exact = [col for col, ncol in cols_norm.items() if ncol == key]
    if exact:
        return exact[0]

    # 2) 模糊匹配（包含关系）
    partial = [col for col, ncol in cols_norm.items() if key in ncol]
    if partial:
        return partial[0]

    return None

# 论文字段对应关系：
# 项目       → PT / SC / WC
# 作品名称   → TI
# 作者单位   → SO
# 区县       → PU
# 年份       → PY
# 联系人电话 → DI
# 作者/作者1/作者2... → AU1 / AU2 （模仿负责人+主研人员）

col_PT = find_col("项目")
col_TI = find_col("作品名称")
col_SO = find_col("作者单位")
col_PU = find_col("区县")
col_PY = find_col("年份")
col_DI = find_col("联系人电话")

# 作者主列（第一作者）——现在会优先选“作者”这一列，而不是“作者单位”
col_AU1 = find_col("作者")

# 其他作者列：作者1、作者2、作者3……
author_other_cols = []
for col in df.columns:
    ncol = cols_norm[col]

    # 跳过主作者列
    if col == col_AU1:
        continue
    # 明确排除“作者单位”这类列
    if "单位" in str(col):
        continue
    # 正常的作者列：以“作者”开头（作者1、作者2、作者3……）
    if ncol.startswith(normalize_name("作者")):
        author_other_cols.append(col)

# SC / WC 用“项目”字段
col_SC = col_PT
col_WC = col_PT

# 论文没有类似“课题状态/立项编号/申报时间”的列，这里统一置空
col_DT = None
col_PD = None
col_SN = None   # 没有原始编号，就让 SN 为空，UT 用 NOID-xxxxx

# ------------------------------
# 2. 构造 AU2（其他作者合成一列，模仿“主研人员”）
# ------------------------------

if author_other_cols:
    # 将作者1、作者2…合并成一个字符串，用中文分号隔开
    au2_series = df[author_other_cols].apply(
        lambda row: "；".join(
            [str(x).strip() for x in row if not pd.isna(x) and str(x).strip() != ""]
        ),
        axis=1
    )
else:
    au2_series = ""

# ------------------------------
# 3. 生成 WoS 源数据字段（完全照 keti_wos 风格）
# ------------------------------

df_map = pd.DataFrame({
    "PT": df[col_PT] if col_PT else "",           # 论文类别：小学论文/初中论文/高中论文…
    "AU1": df[col_AU1] if col_AU1 else "",        # 第一作者/作者
    "AU2": au2_series if isinstance(au2_series, pd.Series) else "",
    "TI": df[col_TI] if col_TI else "",
    "SO": df[col_SO] if col_SO else "",
    "DT": df[col_DT] if col_DT else "",           # 这里暂无，就留空
    "SC": df[col_SC] if col_SC else "",           # 研究领域：小学论文/初中论文…
    "WC": df[col_WC] if col_WC else "",           # 学科类别：同上
    "PU": df[col_PU] if col_PU else "",
    "PY": df[col_PY] if col_PY else "",
    "PD": df[col_PD] if col_PD else "",           # 暂无精确日期，先留空
    "DI": df[col_DI] if col_DI else "",
    "SN": df[col_SN] if col_SN else ""            # 没有原始编号
})

# -------- 每条记录生成唯一 UT（与 keti_wos 完全同逻辑）--------
df_map["rowid"] = np.arange(1, len(df_map) + 1)

df_map["SN_filled"] = df_map["SN"].fillna("").astype(str)

df_map["UT"] = np.where(
    df_map["SN_filled"] == "",
    df_map["rowid"].map(lambda x: f"NOID-{x:05d}"),
    df_map.apply(lambda r: f"{r['SN_filled']}-{int(r['rowid']):05d}", axis=1)
)

# ------------------------------
# 4. 构造 WoS 文本记录生成器（保持字段顺序一致）
# ------------------------------

wos_fields = [
    "PT","AU","AF","TI","SO","LA","DT","DE","ID","AB","C1","RP","EM",
    "FU","FX","CR","NR","TC","Z9","UT","PM","DI","EA","PY","VL","IS",
    "BP","EP","PD","PG","WC","SC","GA","PU","PI","PA","SN","J9","JI",
    "PN","BN"
]

def format_record(row):
    vals = {k: "" for k in wos_fields}

    # PT
    vals["PT"] = str(row.PT) if not pd.isna(row.PT) else ""

    # 作者 = 作者 + 其他作者（**不再包含作者单位**）
    au = split_multi(row.AU1) + split_multi(row.AU2)
    au = list(dict.fromkeys(au))  # 去重（保留顺序）
    vals["AU"] = au
    vals["AF"] = au

    # TI 换行
    vals["TI"] = indent_text(row.TI)

    # SO / J9 / JI
    so = str(row.SO).strip()
    vals["SO"] = so
    vals["J9"] = so
    vals["JI"] = so

    # 其他字段（按 keti_wos 的写法）
    vals["DT"] = str(row.DT)
    vals["WC"] = split_multi(row.WC)
    vals["SC"] = split_multi(row.SC)
    vals["PU"] = str(row.PU)
    # PY 提取 4 位年份
    vals["PY"] = re.findall(r"\d{4}", str(row.PY))[0] if re.findall(r"\d{4}", str(row.PY)) else ""
    vals["PD"] = str(row.PD).strip()
    vals["DI"] = str(row.DI).strip()
    vals["SN"] = str(row.SN).strip()
    vals["UT"] = str(row.UT).strip()

    # 生成最终文本
    lines = []

    for tag in wos_fields:
        v = vals[tag]
        if isinstance(v, list):
            if len(v) == 0:
                lines.append(f"{tag} \n")
            else:
                lines.append(f"{tag} {v[0]}\n")
                for x in v[1:]:
                    lines.append(f"   {x}\n")
        else:
            if "\n" in str(v):  # 多行内容（如 TI）
                parts = v.split("\n")
                lines.append(f"{tag} {parts[0]}\n")
                for x in parts[1:]:
                    lines.append(f"   {x}\n")
            else:
                lines.append(f"{tag} {v}\n")

    lines.append("ER\n\n")
    return "".join(lines)

# ------------------------------
# 5. 写出完整 WoS 格式文件
# ------------------------------

header = "FN Thomson Reuters Web of Science\nVR 1.0\n\n"
footer = "EF\n"

records = "".join(df_map.apply(format_record, axis=1))

output_txt = header + records + footer

with open("lunwen_wos.txt", "w", encoding="utf-8") as f:
    f.write(output_txt)

print("已生成：lunwen_wos.txt")
print("记录条数：", len(df_map))
