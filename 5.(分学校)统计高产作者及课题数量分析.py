# -*- coding: utf-8 -*-
"""
从 keti_wos.txt 读取数据，为所有单位绘制（只保存 Plotly HTML 图）：
1) authors_over_time.html
2) top_authors.html
"""

import os
import re
import pandas as pd
import plotly.graph_objects as go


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
        for au in row["AU_list"]:
            rows.append({"Author": au, "Year": row["PY"]})
    return pd.DataFrame(rows)


# ============ 主流程 ============
def main():
    wos_path = r"D:\教师发展样态识别与评估\keti_wos.txt"
    output_root = r"D:\教师发展样态识别与评估\分学校教育评估集成网站"
    os.makedirs(output_root, exist_ok=True)

    df_wos = parse_wos_txt(wos_path)

    grouped_by_unit = {unit: g.copy() for unit, g in df_wos.groupby("SO")}

    # 遍历所有单位
    for unit, df_unit in grouped_by_unit.items():
        unit_name = (unit or "").strip()
        if unit_name == "":
            print("跳过空单位")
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

        # 展开作者
        df_auth = explode_authors(df_unit)
        if df_auth.empty:
            print("  → 无作者信息，跳过")
            continue

        df_auth["Year_num"] = pd.to_numeric(df_auth["Year"], errors="coerce")
        df_auth = df_auth.dropna(subset=["Year_num"])
        df_auth["Year_num"] = df_auth["Year_num"].astype(int)

        if df_auth.empty:
            print("  → 无有效年份，跳过")
            continue

        df_year = df_auth.groupby("Year_num").size().sort_index()

        # ==========================================
        # 图 1（Plotly HTML 年度趋势图）
        # ==========================================
        fig_html1 = go.Figure()

        fig_html1.add_trace(go.Scatter(
            x=df_year.index,
            y=df_year.values,
            mode="lines+markers",
            line=dict(color="black", width=1.5),
            marker=dict(color="#0055aa", size=20),  # 深蓝点
            name="年度趋势"
        ))

        fig_html1.update_layout(
            title=f"{unit_name} - 教师参与课题年度趋势",
            xaxis_title="年份",
            yaxis_title="参与次数字（人次）",
            template="simple_white",
            font=dict(size=20)
        )

        html1_path = os.path.join(unit_dir, "authors_over_time.html")
        fig_html1.write_html(html1_path)

        # =======================================================
        # 图 2（Plotly HTML Top30）
        # =======================================================
        df_top = df_auth.groupby("Author").size().sort_values(ascending=False).head(30)

        fig_html2 = go.Figure()

        fig_html2.add_trace(go.Bar(
            x=df_top.sort_values().values,
            y=df_top.sort_values().index,
            orientation='h',
            marker=dict(color="#2700d1")  # 深蓝柱
        ))

        fig_html2.update_layout(
            title=f"{unit_name} - 高产教师 Top 30",
            xaxis_title="参与次数",
            yaxis_title="教师",
            template="simple_white",
            font=dict(size=20)
        )

        html2_path = os.path.join(unit_dir, "top_authors.html")
        fig_html2.write_html(html2_path)


if __name__ == "__main__":
    main()
