# Teacher Research Analytics Toolkit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21510361.svg)](https://doi.org/10.5281/zenodo.21510361)

A bibliometric-inspired toolkit for quantitative analysis of teacher research outputs (projects, papers, curriculum reform results) in Chinese K-12 education contexts.

---

## Background

This toolkit converts teacher research data (Excel format) into WoS (Web of Science) compatible plain-text format, then applies bibliometric methods to perform topic evolution, factor extraction, and collaboration network analysis at both regional and school levels.

---

## Repository Structure

```
.
├── 00_data_conversion/
│   ├── kegai_to_wos.ipynb          # Curriculum reform results → WoS format
│   ├── keti_to_wos.ipynb           # Research projects → WoS format
│   └── lunwen_to_wos.ipynb         # Academic papers → WoS format
│
├── 01_regional_analysis/
│   ├── 01_institution_author_stats.ipynb   # Institution & author frequency analysis
│   ├── 02_topic_evolution.ipynb            # Topic evolution over time
│   ├── 03_topic_factor_analysis.ipynb      # Topic factor extraction (FA)
│   └── 04_collaboration_network.ipynb      # Author collaboration network
│
└── 02_school_analysis/
    ├── 05_prolific_authors.ipynb           # Prolific author statistics per school
    ├── 06_topic_wordcloud.ipynb            # Topic evolution & word cloud per school
    ├── 07_topic_factors_school.ipynb       # Factor analysis per school
    └── 08_author_network_school.ipynb      # Collaboration network per school
```

Each module provides two output modes in separate notebook cells:
- **Interactive HTML** — built with Plotly / Pyvis, suitable for web presentation
- **Static PDF** — built with Matplotlib, print-ready at 6-inch width / 300 dpi

---

## Data Preparation

Run format conversion first to generate a WoS-compatible `.txt` file:

| Source data | Conversion notebook | Output file |
|-------------|--------------------|-----------  |
| Curriculum reform Excel | `00_data_conversion/kegai_to_wos.ipynb` | `kegai_wos.txt` |
| Research projects Excel | `00_data_conversion/keti_to_wos.ipynb` | `keti_wos.txt` |
| Academic papers Excel | `00_data_conversion/lunwen_to_wos.ipynb` | `lunwen_wos.txt` |

Set the path to your generated `.txt` file in the `wos_txt_path` variable at the top of each analysis notebook.

---

## Dependencies

```bash
pip install metaknowledge pandas numpy plotly pyvis networkx \
            hanlp factor_analyzer matplotlib seaborn fa2 regex
```

> HanLP will automatically download its pre-trained tokenisation model on first run (internet connection required).

---

## Module Overview

### 00 — Data Conversion

Maps raw Excel fields to WoS two-letter tags (TI / AU / SO / PY / SC / UT etc.). Handles multi-sheet merging, author name cleaning, and unique record ID generation.

### 01 — Regional Analysis

| Module | Method | Key outputs |
|--------|--------|-------------|
| Institution & author stats | Frequency count + time-series bubble chart | Top-30 institution / author rankings and annual output |
| Topic evolution | Sliding-window term frequency | Topic heatmap, timeline |
| Topic factor extraction | KMO test + principal axis factoring + Varimax rotation | Factor loading heatmap, topic network |
| Collaboration network | Co-occurrence matrix + ForceAtlas2 + community detection | Top-200 author network (HTML / PDF) |

### 02 — School-level Analysis

Builds an independent analysis view for each school. All schools are processed automatically in a single run, with output files organised into per-school subdirectories.

---

## Privacy Notes

- Raw Excel data and generated WoS `.txt` files are excluded from version control via `.gitignore`
- Path variables (`wos_txt_path`, `out_dir`) are set locally in each notebook and not committed
- Analysis output figures (HTML / PDF) are also excluded from version control

---

## License

MIT

---

## Citation

If you use this toolkit in your research, please cite the archived release.

**APA**
**BibTeX**

```bibtex
@software{liu_teacher_research_analytics_2026,
  author    = {Liu, Fei},
  title     = {Teacher Research Analytics Toolkit: bibliometric analysis of
               teacher research outputs in Chinese K-12 education},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21510361},
  url       = {https://doi.org/10.5281/zenodo.21510361}
}
```
