# -*- coding: utf-8 -*-
"""
ProjectBiblioPlotly: 课题 WoS 全文本计量分析（Plotly 交互版）

功能：
1) 前N个单位课题数量（横线 + 气泡）
2) 不同单位随时间的课题数量（Institutions' Production over Time）
3) 前N个教师课题数量（横线 + 气泡）
4) 不同教师随时间变化的课题数量（Authors' Production over Time）

输出：
- 所有图保存为 PDF，宽度固定为 6 英寸（适合论文插图）
- 点大小随数据变化，并按 6 英寸宽度优化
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

        # 灰度配色：适合 SCI / 打印
        self.npg_blue = "#404040"                 # 深灰点
        self.npg_line = "rgba(186,186,186,0.7)"   # 浅灰线

        # 论文插图尺寸：6 英寸宽，按 300 dpi 换算到像素
        self.fig_width_in = 6
        self.dpi = 300
        self.fig_width_px = int(self.fig_width_in * self.dpi)  # 6 * 300 = 1800 px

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

    def plot_top_institutions(self, n: int = 30, pdf_file: str = "top_institutions.pdf"):
        """
        前 n 个单位课题数量（横线 + 气泡），保存为 PDF
        """
        inst_series = self._get_top_institutions_series()
        top_inst = (
            inst_series.value_counts()
            .head(n)
            .sort_values(ascending=True)
            .reset_index()
        )
        top_inst.columns = ["SO", "count"]

        # 点大小范围为 4–16，适合 6 英寸宽的横向布局
        max_count = top_inst["count"].max()
        min_size = 4
        max_size = 16

        fig = go.Figure()

        for _, row in top_inst.iterrows():
            so = row["SO"]
            cnt = row["count"]
            size_end = min_size + (cnt / max_count) * (max_size - min_size)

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
                hoverinfo="skip",
                showlegend=False
            ))

        # 高度按对象数量自适应；宽度用 fig_width_px 输出时指定
        height_px = 22 * len(top_inst) + 180

        fig.update_layout(
            title=f"Top {n} Institutions by Project Count",
            xaxis_title="Number of Projects",
            yaxis_title="Institution (SO)",
            template="simple_white",
            height=height_px,
            width=self.fig_width_px
        )

        # 输出为论文插图 PDF（矢量）
        fig.write_image(pdf_file, width=self.fig_width_px, height=height_px)

    # ==================== 图2：单位随时间 ====================

    def plot_institutions_over_time(
        self,
        top_n: int = 30,
        pdf_file: str = "institutions_over_time.pdf"
    ):
        """
        单位随时间的课题数量（气泡条形图），保存为 PDF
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

        # 气泡大小：6–18，时间图点略大一点
        max_count = inst_year_top["count"].max()
        min_size = 6
        max_size = 18
        inst_year_top["size"] = min_size + (inst_year_top["count"] / max_count) * (max_size - min_size)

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
            hoverinfo="skip",
            name="Projects"
        ))

        height_px = 26 * top_n + 200

        fig.update_layout(
            title=f"Institutions' Production over Time (Top {top_n} Institutions)",
            xaxis_title="Year",
            yaxis_title="Institution (SO)",
            xaxis=dict(dtick=1),
            template="simple_white",
            height=height_px,
            width=self.fig_width_px
        )

        fig.write_image(pdf_file, width=self.fig_width_px, height=height_px)

    # ==================== 图3：前N个教师 ====================

    def plot_top_authors(self, n: int = 30, pdf_file: str = "top_authors.pdf"):
        """
        前 n 位教师课题数量（横线 + 气泡），保存为 PDF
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
        min_size = 4
        max_size = 16

        fig = go.Figure()

        for _, row in top_authors.iterrows():
            au = row["author"]
            cnt = row["count"]
            size_end = min_size + (cnt / max_count) * (max_size - min_size)

            fig.add_trace(go.Scatter(
                x=[0, cnt],
                y=[au, au],
                mode="lines+markers",
                line=dict(color="lightgray", width=2),
                marker=dict(
                    size=[0.1, size_end],
                    color=[self.npg_blue, self.npg_blue]
                ),
                hoverinfo="skip",
                showlegend=False
            ))

        height_px = 22 * len(top_authors) + 180

        fig.update_layout(
            title=f"Top {n} Authors by Project Count",
            xaxis_title="Number of Projects",
            yaxis_title="Author",
            template="simple_white",
            height=height_px,
            width=self.fig_width_px
        )

        fig.write_image(pdf_file, width=self.fig_width_px, height=height_px)

    # ==================== 图4：Authors' Production over Time ====================

    def plot_authors_over_time(
        self,
        top_n: int = 30,
        pdf_file: str = "authors_over_time.pdf"
    ):
        """
        教师随时间变化的课题数量（Authors' Production over Time 气泡条形图），保存为 PDF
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

        # 气泡大小：6–18
        max_count = author_year["count"].max()
        min_size = 6
        max_size = 18
        author_year["size"] = min_size + (author_year["count"] / max_count) * (max_size - min_size)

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
            hoverinfo="skip",
            name="Projects"
        ))

        height_px = 26 * top_n + 200

        fig.update_layout(
            title=f"Authors' Production over Time (Top {top_n} Authors)",
            xaxis_title="Year",
            yaxis_title="Author",
            xaxis=dict(dtick=1),
            template="simple_white",
            height=height_px,
            width=self.fig_width_px
        )

        fig.write_image(pdf_file, width=self.fig_width_px, height=height_px)

    # ==================== 一键跑完 ====================

    def run_all(self):
        """一键生成四个 PDF 图"""
        self.plot_top_institutions(n=30, pdf_file="top_institutions.pdf")
        self.plot_institutions_over_time(top_n=30, pdf_file="institutions_over_time.pdf")
        self.plot_top_authors(n=30, pdf_file="top_authors.pdf")
        self.plot_authors_over_time(top_n=30, pdf_file="authors_over_time.pdf")


# ==================== 使用示例 ====================
if __name__ == "__main__":
    # 替换为你的 WoS 全文本文件路径
    biblio = ProjectBiblioPlotly("keti_wos.txt")
    biblio.run_all()
