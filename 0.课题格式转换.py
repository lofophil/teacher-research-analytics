import pandas as pd
import numpy as np
import regex as re
import textwrap

# ------------------------------
# 工具函数
# ------------------------------

def normalize_name(s):
    """模拟 R 的 norm_name：全角转半角、去空白、中点等"""
    if s is None:
        return ""
    s = str(s)
    # 全角转半角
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
    if pd.isna(s) or s.strip() == "":
        return ""
    s = re.sub(r"[\r\n]+", " ", str(s))
    wrapped = textwrap.fill(s, width=width)
    lines = wrapped.split("\n")
    return lines[0] + "".join("\n   " + l for l in lines[1:])

# ------------------------------
# 1. 读取数据
# ------------------------------
input_excel = "D:\教师发展样态识别与评估\科研数据\课题.xlsx"
df = pd.read_excel(input_excel)

# ------------------------------
# 2. 列名标准化并匹配
# ------------------------------

cols_norm = {col: normalize_name(col) for col in df.columns}

def find_col(keyword):
    key = normalize_name(keyword)
    for col, ncol in cols_norm.items():
        if ncol == key or key in ncol:
            return col
    return None


# 字段映射
col_PT = find_col("级别")
col_AU1 = find_col("负责人")
col_AU2 = find_col("主研人员")
col_TI = find_col("课题名称")
col_SO = find_col("承担单位")
col_DT = find_col("课题状态")
col_SC = find_col("选题分类")
col_WC = find_col("课题类别")
col_PU = find_col("区域")
col_PY = find_col("立项年份")
col_PD = find_col("申报时间")
col_DI = find_col("联系电话")
col_SN = find_col("立项编号")

# ------------------------------
# 3. 生成 WoS 源数据字段
# ------------------------------

df_map = pd.DataFrame({
    "PT": df[col_PT] if col_PT else "",
    "AU1": df[col_AU1] if col_AU1 else "",
    "AU2": df[col_AU2] if col_AU2 else "",
    "TI": df[col_TI] if col_TI else "",
    "SO": df[col_SO] if col_SO else "",
    "DT": df[col_DT] if col_DT else "",
    "SC": df[col_SC] if col_SC else "",
    "WC": df[col_WC] if col_WC else "",
    "PU": df[col_PU] if col_PU else "",
    "PY": df[col_PY] if col_PY else "",
    "PD": df[col_PD] if col_PD else "",
    "DI": df[col_DI] if col_DI else "",
    "SN": df[col_SN] if col_SN else ""
})

# -------- 每条记录生成唯一 UT（不删行！）--------
df_map["rowid"] = np.arange(1, len(df_map) + 1)

df_map["SN_filled"] = df_map["SN"].fillna("").astype(str)

df_map["UT"] = np.where(
    df_map["SN_filled"] == "",
    df_map["rowid"].map(lambda x: f"NOID-{x:05d}"),
    df_map.apply(lambda r: f"{r['SN_filled']}-{int(r['rowid']):05d}", axis=1)
)


# ------------------------------
# 4. 构造 WoS 文本记录生成器
# ------------------------------

wos_fields = [
    "PT","AU","AF","TI","SO","LA","DT","DE","ID","AB","C1","RP","EM",
    "FU","FX","CR","NR","TC","Z9","UT","PM","DI","EA","PY","VL","IS",
    "BP","EP","PD","PG","WC","SC","GA","PU","PI","PA","SN","J9","JI",
    "PN","BN"
]

def format_record(row):
    vals = {k: "" for k in wos_fields}

    # 基本字段写入
    vals["PT"] = str(row.PT) if not pd.isna(row.PT) else ""

    # 负责人 + 主研人员 → AU / AF
    au = split_multi(row.AU1) + split_multi(row.AU2)
    au = list(dict.fromkeys(au))  # 去重（保留顺序）
    vals["AU"] = au
    vals["AF"] = au

    # TI 换行
    vals["TI"] = indent_text(row.TI)

    # 单位（同步到 SO / J9 / JI）
    so = str(row.SO).strip()
    vals["SO"] = so
    vals["J9"] = so
    vals["JI"] = so

    # 其他字段
    vals["DT"] = str(row.DT)
    vals["WC"] = split_multi(row.WC)
    vals["SC"] = split_multi(row.SC)
    vals["PU"] = str(row.PU)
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

with open("keti_wos.txt", "w", encoding="utf-8") as f:
    f.write(output_txt)

print("已生成：keti_wos.txt")
