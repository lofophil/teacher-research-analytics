# -*- coding: utf-8 -*-
"""
从 keti_wos.txt 读取数据，为所有单位绘制：
1) authors_over_time.png
2) top_authors.png
"""

import os
import re
import pandas as pd
import matplotlib.pyplot as plt

# ============ 字体设置（支持中文） ============
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# ============ 解析 WoS 文本文件函数 ============
def parse_wos_txt(wos_path):
    MULTI_VALUE_TAGS = {"AU", "AF", "SC", "WC", "C1"}
    MULTILINE_TEXT_TAGS = {"TI", "AB", "FX"}

    records = []
    curr, curr_tag = {}, None

    with open(wos_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")

            if line.startswith("FN ") or line.startswith("VR "):
                continue

            if line.strip() == "EF":
                break

            if line.strip() == "ER":
                if curr:
                    records.append(curr)
                curr, curr_tag = {}, None
                continue

            if not line.strip():
                continue

            m = re.match(r"^([A-Z0-9]{2}) (.*)$", line)
            if m:
                tag, val = m.group(1), m.group(2)
                curr_tag = tag

                if tag in MULTI_VALUE_TAGS:
                    curr[tag] = [val.strip()] if val.strip() else []
                else:
                    curr[tag] = val
                continue

            if line.startswith("   ") and curr_tag:
                cont = line[3:]
                if curr_tag in MULTI_VALUE_TAGS:
                    if cont.strip():
                        curr[curr_tag].append(cont.strip())
                elif curr_tag in MULTILINE_TEXT_TAGS:
                    curr[curr_tag] = curr.get(curr_tag, "") + "\n" + cont
                else:
                    curr[curr_tag] = curr.get(curr_tag, "") + " " + cont

    rows = []
    for rec in records:
        au = rec.get("AU", [])
        if isinstance(au, str):
            au = [au]
        if not isinstance(au, list):
            au = []

        rows.append({
            "UT": rec.get("UT", "").strip(),
            "TI": rec.get("TI", "").strip(),
            "SO": rec.get("SO", "").strip(),
            "PY": rec.get("PY", "").strip(),
            "PU": rec.get("PU", "").strip(),
            "SC": rec.get("SC", []),
            "WC": rec.get("WC", []),
            "AU_list": au,
        })

    return pd.DataFrame(rows)

# ============ 展开作者函数 ============
def explode_authors(df_unit):
    rows = []
    for _, row in df_unit.iterrows():
        year = row["PY"]
        authors = row["AU_list"]
        for au in authors:
            rows.append({"Author": au, "Year": year})
    return pd.DataFrame(rows)

# ============ 主流程 ============
def main():
    wos_path = r"D:\教师发展样态识别与评估\keti_wos.txt"
    output_root = r"D:\教师发展样态识别与评估\分学校教育评估报告图"
    os.makedirs(output_root, exist_ok=True)


    df_wos = parse_wos_txt(wos_path)


    grouped_by_unit = {unit: g.copy() for unit, g in df_wos.groupby("SO")}


    # ★ 遍历所有单位，而不是[:3]
    for unit, df_unit in grouped_by_unit.items():
        unit_name = (unit or "").strip()
        if unit_name == "":
            # 跳过 SO 为空的记录
            print("\n发现 SO 为空的记录集合，已跳过。")
            continue



        # 清洗文件夹名称
        safe_unit = (
            unit_name.replace("\\", "_")
                     .replace("/", "_")
                     .replace(":", "_")
                     .replace("*", "_")
                     .replace("?", "_")
                     .replace("\"", "_")
                     .replace("<", "_")
                     .replace(">", "_")
                     .replace("|", "_")
        )
        unit_dir = os.path.join(output_root, safe_unit)
        os.makedirs(unit_dir, exist_ok=True)

        df_auth = explode_authors(df_unit)
        if df_auth.empty:
            print("  → 无作者信息，跳过")
            continue

        # 年份转数值
        df_auth["Year_num"] = pd.to_numeric(df_auth["Year"], errors="coerce")
        df_auth = df_auth.dropna(subset=["Year_num"])
        df_auth["Year_num"] = df_auth["Year_num"].astype(int)

        if df_auth.empty:
            print("  → 无有效年份信息，跳过")
            continue

        # ---------------------------
        # 图1：authors_over_time
        # ---------------------------
        df_year = df_auth.groupby("Year_num").size().sort_index()

        plt.figure(figsize=(6, 4), dpi=600)

        # 点为深蓝，线为黑
        plt.scatter(df_year.index, df_year.values, color="#0055aa", s=18)
        plt.plot(df_year.index, df_year.values, color="black", linewidth=0.5)

        # 强制 X 轴只显示整数年份
        plt.xticks(df_year.index, fontsize=8)  # ← 关键修改

        plt.title(f"{unit_name}\n教师参与课题年度趋势", fontsize=10)
        plt.xlabel("年份", fontsize=9)
        plt.ylabel("参与次数字（人次）", fontsize=9)
        plt.grid(True, linestyle="--", alpha=0.1)
        plt.tight_layout()

        f1 = os.path.join(unit_dir, "authors_over_time.png")
        plt.savefig(f1, bbox_inches="tight")
        plt.close()


        # ---------------------------
        # 图2：top_authors（前30）
        # ---------------------------
        df_top = (
            df_auth.groupby("Author")
                   .size()
                   .sort_values(ascending=False)
                   .head(30)
        )

        plt.figure(figsize=(6, 6), dpi=600)

        # 深蓝色柱状图
        df_top.sort_values().plot(kind="barh", color="#2700d1")

        plt.title(f"{unit_name}\n高产教师 Top 30", fontsize=10)
        plt.xlabel("参与次数", fontsize=10)

        # Y轴字体缩小
        plt.yticks(fontsize=8)

        plt.grid(True, linestyle="--", alpha=0.1)
        plt.tight_layout()

        f2 = os.path.join(unit_dir, "top_authors.png")
        plt.savefig(f2, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    main()
