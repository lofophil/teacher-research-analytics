# -*- coding: utf-8 -*-
"""
ProjectBiblioPlotly: 课题 WoS 全文本计量分析（Plotly 交互版）

功能：
1) 前N个单位课题数量（横线 + 气泡）
2) 不同单位随时间的课题数量（Institutions' Production over Time）
3) 前N个教师课题数量（横线 + 气泡）
4) 不同教师随时间变化的课题数量（Authors' Production over Time）
"""

import metaknowledge as mk
import pandas as pd
import plotly.graph_objects as go


class ProjectBiblioPlotly:
    def __init__(self, wos_path: str):
        """
        参数
        ----
        wos_path : str
            WoS 全文本路径（如 keti_wos.txt）
        """
        self.wos_path = wos_path

        # NPG 风格色板
        self.npg_colors = [
            "#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F",
            "#8491B4", "#91D1C2", "#DC0000", "#7E6148", "#B09C85"
        ]
        self.npg_blue = "#404040"
        self.npg_line = "rgba(186,186,186,0.7)"

        # 数据占位
        self.RC = None
        self.df = None
        self.author_df = None

        # 初始化加载与预处理
        self._load_wos()
        self._build_df()
        self._build_author_df()

    # ==================== 内部方法 ====================

    def _load_wos(self):
        """读取 WoS 全文本"""
        self.RC = mk.RecordCollection(self.wos_path)

    def _build_df(self):
        """构建主表 df：每行一条课题记录，含 SO / PY / authors (list)"""
        rows = []
        for R in self.RC:
            so = R.get("journal", None)    # 单位
            year = R.get("year", None)     # 年份
            authors = getattr(R, "authors", None)
            if authors is None:
                authors = []
            authors = [str(a).strip() for a in authors if str(a).strip() != ""]
            rows.append({"SO": so, "PY": year, "authors": authors})

        self.df = pd.DataFrame(rows)

    def _build_author_df(self):
        """构建作者-年份展开表 author_df"""
        author_df = self.df.explode("authors").rename(columns={"authors": "author"})
        author_df = author_df.dropna(subset=["author"])
        author_df["author"] = author_df["author"].astype(str).str.strip()
        author_df = author_df[author_df["author"] != ""]
        self.author_df = author_df

    # ==================== 工具方法 ====================

    def _get_top_institutions_series(self):
        inst_series = (
            self.df["SO"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        inst_series = inst_series[inst_series != ""]
        return inst_series

    # ==================== 图1：前N个单位 ====================

    def plot_top_institutions(self, n: int = 30, html_file: str = "top_institutions.html"):
        """
        前 n 个单位课题数量（横线 + 气泡）
        """
        inst_series = self._get_top_institutions_series()
        top_inst = (
            inst_series.value_counts()
            .head(n)
            .sort_values(ascending=True)
            .reset_index()
        )
        top_inst.columns = ["SO", "count"]

        max_count = top_inst["count"].max()
        fig = go.Figure()

        for _, row in top_inst.iterrows():
            so = row["SO"]
            cnt = row["count"]
            size_end = 10 + (cnt / max_count) * 30

            fig.add_trace(go.Scatter(
                x=[0, cnt],
                y=[so, so],
                mode="lines+markers",
                line=dict(color="lightgray", width=2),
                marker=dict(
                    size=[0.1, size_end],
                    color=[self.npg_blue, self.npg_blue]
                ),
                text=[f"{so}：{cnt}", f"{so}：{cnt}"],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False
            ))

        fig.update_layout(
            title=f"Top {n} Institutions by Project Count",
            xaxis_title="Number of Projects",
            yaxis_title="Institution (SO)",
            template="simple_white",
            height=25 * len(top_inst) + 150,
        )

        fig.write_html(html_file)

    # ==================== 图2：单位随时间 ====================

    def plot_institutions_over_time(
        self,
        top_n: int = 30,
        html_file: str = "institutions_over_time.html"
    ):
        """
        单位随时间的课题数量（气泡条形图）
        """
        inst_series = self._get_top_institutions_series()
        top_inst_names = (
            inst_series.value_counts()
            .head(top_n)
            .index
            .tolist()
        )

        inst_year = (
            self.df.dropna(subset=["SO", "PY"])
                   .assign(SO=lambda d: d["SO"].astype(str).str.strip())
                   .query("SO != ''")
                   .groupby(["SO", "PY"], observed=True)
                   .size()
                   .reset_index(name="count")
        )

        inst_year_top = inst_year[inst_year["SO"].isin(top_inst_names)].copy()

        # 单位按总量排序
        order_inst = (
            inst_year_top.groupby("SO", observed=True)["count"].sum()
            .sort_values(ascending=True)
            .index
            .tolist()
        )
        inst_year_top["SO"] = pd.Categorical(
            inst_year_top["SO"],
            categories=order_inst,
            ordered=True
        )

        # 每单位起止年份
        span_inst = (
            inst_year_top.groupby("SO", observed=True)["PY"]
            .agg(["min", "max"])
            .reset_index()
        )

        # 气泡大小
        max_count = inst_year_top["count"].max()
        inst_year_top["size"] = 10 + (inst_year_top["count"] / max_count) * 30

        fig = go.Figure()

        # 水平线
        for _, row in span_inst.iterrows():
            so = row["SO"]
            fig.add_trace(go.Scatter(
                x=[row["min"], row["max"]],
                y=[so, so],
                mode="lines",
                line=dict(color=self.npg_line, width=2),
                hoverinfo="skip",
                showlegend=False
            ))

        # 气泡
        fig.add_trace(go.Scatter(
            x=inst_year_top["PY"],
            y=inst_year_top["SO"],
            mode="markers",
            marker=dict(
                size=inst_year_top["size"],
                color=self.npg_blue,
                opacity=0.9
            ),
            text=[
                f"单位：{so}<br>年份：{py}<br>课题数：{cnt}"
                for so, py, cnt in zip(
                    inst_year_top["SO"],
                    inst_year_top["PY"],
                    inst_year_top["count"]
                )
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Projects"
        ))

        fig.update_layout(
            title=f"Institutions' Production over Time (Top {top_n} Institutions)",
            xaxis_title="Year",
            yaxis_title="Institution (SO)",
            xaxis=dict(dtick=1),
            template="simple_white",
            height=30 * top_n + 150,
        )

        fig.write_html(html_file)

    # ==================== 图3：前N个教师 ====================

    def plot_top_authors(self, n: int = 30, html_file: str = "top_authors.html"):
        """
        前 n 位教师课题数量（横线 + 气泡）
        """
        top_authors = (
            self.author_df["author"]
            .value_counts()
            .head(n)
            .sort_values(ascending=True)
            .reset_index()
        )
        top_authors.columns = ["author", "count"]

        max_count = top_authors["count"].max()
        fig = go.Figure()

        for _, row in top_authors.iterrows():
            au = row["author"]
            cnt = row["count"]
            size_end = 10 + (cnt / max_count) * 30

            fig.add_trace(go.Scatter(
                x=[0, cnt],
                y=[au, au],
                mode="lines+markers",
                line=dict(color="lightgray", width=2),
                marker=dict(
                    size=[0.1, size_end],
                    color=[self.npg_blue, self.npg_blue]
                ),
                text=[f"{au}：{cnt}", f"{au}：{cnt}"],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False
            ))

        fig.update_layout(
            title=f"Top {n} Authors by Project Count",
            xaxis_title="Number of Projects",
            yaxis_title="Author",
            template="simple_white",
            height=25 * len(top_authors) + 150,
        )

        fig.write_html(html_file)

    # ==================== 图4：Authors' Production over Time ====================

    def plot_authors_over_time(
        self,
        top_n: int = 30,
        html_file: str = "authors_over_time.html"
    ):
        """
        教师随时间变化的课题数量（Authors' Production over Time 气泡条形图）
        """
        top_auth_names = (
            self.author_df["author"]
            .value_counts()
            .head(top_n)
            .index
            .tolist()
        )

        author_year = (
            self.author_df[self.author_df["author"].isin(top_auth_names)]
            .dropna(subset=["PY"])
            .groupby(["author", "PY"], observed=True)
            .size()
            .reset_index(name="count")
        )

        # 作者按总量排序
        order_auth = (
            author_year.groupby("author", observed=True)["count"].sum()
            .sort_values(ascending=True)
            .index
            .tolist()
        )
        author_year["author"] = pd.Categorical(
            author_year["author"],
            categories=order_auth,
            ordered=True
        )

        # 起止年份
        span_auth = (
            author_year.groupby("author", observed=True)["PY"]
            .agg(["min", "max"])
            .reset_index()
        )

        # 气泡大小
        max_count = author_year["count"].max()
        author_year["size"] = 10 + (author_year["count"] / max_count) * 30

        fig = go.Figure()

        # 水平线
        for _, row in span_auth.iterrows():
            au = row["author"]
            fig.add_trace(go.Scatter(
                x=[row["min"], row["max"]],
                y=[au, au],
                mode="lines",
                line=dict(color=self.npg_line, width=2),
                hoverinfo="skip",
                showlegend=False
            ))

        # 气泡
        fig.add_trace(go.Scatter(
            x=author_year["PY"],
            y=author_year["author"],
            mode="markers",
            marker=dict(
                size=author_year["size"],
                color=self.npg_blue,
                opacity=0.9
            ),
            text=[
                f"教师：{a}<br>年份：{py}<br>课题数：{cnt}"
                for a, py, cnt in zip(
                    author_year["author"],
                    author_year["PY"],
                    author_year["count"]
                )
            ],
            hovertemplate="%{text}<extra></extra>",
            name="Projects"
        ))

        fig.update_layout(
            title=f"Authors' Production over Time (Top {top_n} Authors)",
            xaxis_title="Year",
            yaxis_title="Author",
            xaxis=dict(dtick=1),
            template="simple_white",
            height=25 * top_n + 150,
        )

        fig.write_html(html_file)

    # ==================== 一键跑完 ====================

    def run_all(self):
        """一键生成四个图"""
        self.plot_top_institutions(n=30, html_file="top_institutions.html")
        self.plot_institutions_over_time(top_n=30, html_file="institutions_over_time.html")
        self.plot_top_authors(n=30, html_file="top_authors.html")
        self.plot_authors_over_time(top_n=30, html_file="authors_over_time.html")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    #替换不同的文件名即可，实现不同数据集的分析
    biblio = ProjectBiblioPlotly("keti_wos.txt")
    biblio.run_all()
