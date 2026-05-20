# VSCode + GitHub 上传操作指南

## 一、准备工作（只做一次）

### 1. 安装必要工具
- [Git](https://git-scm.com/downloads) — 版本控制
- [VSCode](https://code.visualstudio.com/) — 编辑器
- VSCode 插件：**Jupyter**（微软官方，搜索 `ms-toolsai.jupyter` 安装）

### 2. 配置 Git 身份
打开 VSCode 终端（Ctrl+\`），运行：

```bash
git config --global user.name "lofohpil"
git config --global user.email "lofocdut@gmail.com"
```

### 3. 在 GitHub 创建仓库
1. 浏览器打开 https://github.com/new
2. 仓库名建议：`teacher-research-analytics`
3. 设为 **Public** 或 Private 均可
4. 勾选 **Add a README file** → Create repository
5. 复制仓库地址（HTTPS 格式）：
   `https://github.com/lofohpil/teacher-research-analytics.git`

---

## 二、本地文件夹结构

在你的电脑上新建文件夹，按如下结构组织：

```
teacher-research-analytics/
├── README.md                    ← 已提供
├── .gitignore                   ← 已提供
├── 00_data_conversion/
│   ├── kegai_to_wos.ipynb
│   ├── keti_to_wos.ipynb
│   └── lunwen_to_wos.ipynb
├── 01_regional_analysis/
│   ├── 01_institution_author_stats.ipynb
│   ├── 02_topic_evolution.ipynb
│   ├── 03_topic_factor_analysis.ipynb
│   └── 04_collaboration_network.ipynb
└── 02_school_analysis/
    ├── 05_prolific_authors.ipynb
    ├── 06_topic_wordcloud.ipynb
    ├── 07_topic_factors_school.ipynb
    └── 08_author_network_school.ipynb
```

---

## 三、在 VSCode 中新建 ipynb 文件

### 方法
1. VSCode 左侧点击文件夹（如 `00_data_conversion`）
2. 右键 → **New File** → 输入 `kegai_to_wos.ipynb` → 回车
3. 文件打开后，右上角选择 Python 内核
4. 按模块逐个创建，每个 notebook 的结构如下：

### ipynb 标准 Cell 结构（每个文件统一格式）

```
Cell 1 [Markdown]  — 模块标题 + 简介
Cell 2 [Code]      — 路径配置（wos_txt_path / out_dir）
Cell 3 [Code]      — 工具函数 / 依赖导入
Cell 4 [Code]      — 核心分析逻辑
Cell 5 [Code]      — 交互式 HTML 输出
Cell 6 [Code]      — 静态 PDF 输出（报告版）
```

### 路径配置 cell 示例（填在每个 notebook 顶部）

```python
# ========== 路径配置 ==========
# 修改为你本地的 WoS 文本路径
wos_txt_path = r"你的路径\keti_wos.txt"

# 修改为你希望保存图表的路径
out_dir = r"你的路径\输出文件夹"
# ================================
```

---

## 四、初始化 Git 并关联远程仓库

在 VSCode 终端中，进入你的项目文件夹：

```bash
cd 你的路径\teacher-research-analytics

git init
git remote add origin https://github.com/lofohpil/teacher-research-analytics.git
git pull origin main --allow-unrelated-histories
```

---

## 五、逐步上传流程

### 每次完成一个模块后：

```bash
# 1. 查看改动
git status

# 2. 添加文件（只添加 .ipynb 和 .md，不添加数据文件）
git add 00_data_conversion/kegai_to_wos.ipynb
git add README.md
git add .gitignore

# 3. 提交
git commit -m "add: 课改成果格式转换 notebook"

# 4. 推送
git push origin main
```

### 推荐的提交节奏（按模块逐步上传）

| 提交次序 | 包含内容 | 提交说明 |
|---------|---------|---------|
| 1 | README.md + .gitignore | `init: project structure and readme` |
| 2 | 00_data_conversion/ 全部 | `add: data conversion notebooks` |
| 3 | 01_regional_analysis/ 1-2 | `add: institution stats and topic evolution` |
| 4 | 01_regional_analysis/ 3-4 | `add: factor analysis and network analysis` |
| 5 | 02_school_analysis/ 5-6 | `add: school-level author and topic analysis` |
| 6 | 02_school_analysis/ 7-8 | `add: school-level factor and network analysis` |

---

## 六、隐私检查清单（上传前逐项确认）

- [ ] `.gitignore` 已包含 `*.xlsx` / `*_wos.txt`
- [ ] 所有 notebook 中的 `wos_txt_path` 改为占位符（不含真实路径中的姓名/单位）
- [ ] 路径中不含具体区县名、学校名
- [ ] 没有误把分析输出的 HTML/PDF 加入 git
- [ ] `git status` 中不出现任何 `.xlsx` 或 `_wos.txt` 文件

---

## 七、GitHub 首页效果

上传完成后，访问 `https://github.com/lofohpil/teacher-research-analytics`，
README.md 会自动渲染为项目说明页，每个 `.ipynb` 文件会在 GitHub 上直接预览。
