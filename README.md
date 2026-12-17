# Coursera Course Catalog — Deduplication, Skew & Sensitivity EDA

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Analysis-Pandas_%2B_CLI-150458?logo=pandas&logoColor=white)
![BI](https://img.shields.io/badge/Dashboard-Streamlit_%2B_Plotly-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-14%2F14_Passing-2E7D32)

Reproducible Python Exploratory Data Analysis (EDA) and sensitivity-testing package auditing `CourseraDataset-Clean.csv` (`8,370` pooled `(Course Url, Keyword)` rows). Preserves the original notebook (`coursera_analysis.ipynb`) untouched while quantifying how multi-keyword duplication (`1,608` courses repeated `+2,277` times), extreme right-tail skew, `1,068` zero-review placeholders, and within-provider heterogeneity reshape the headline Beginner-vs.-Advanced review ratio.

---

## Executive Audit Findings

| Estimator / Granularity | Row / Course Scope | Beginner vs. Advanced Ratio | Key Analytical Finding |
|---|---:|---:|---|
| **Historical Pooled Mean** | `8,370` `(Course Url, Keyword)` rows | **`5.07×`** (`2,539.6` vs. `500.5`) | Inflated by popular courses appearing under multiple search keywords (`1,608` multi-keyword courses) |
| **Deduplicated Unique Mean** | **`6,093` unique `Course Url`s** | **`3.68×`** (`1,569.1` vs. `426.9`) | Deduplicating by `Course Url` cuts the headline mean ratio by `-27.4%` |
| **Deduplicated Unique Median** | **`6,093` unique `Course Url`s** | **`1.13×`** (`127.0` vs. `112.0`) | Typical courses show near-parity across levels once heavy right-tail outliers are controlled |
| **Predeclared Top-1% Trimming** | Excludes top `1%` review outliers | **`-46.36%` deduplicated mean shift** | Headline means are dominated by a tiny cluster of mega-reviewed flagship courses |
| **Within-Provider Direction** | `17` multi-level providers | **`2/17` mean & `7/17` median reversals** | Catalog-wide averages mask reversals inside individual course providers |
| **Zero-Review Sentinels** | **`1,068` unique courses (`17.5%`)** | Explicitly retained & toggleable | Preserving unrated courses prevents selection bias from silent filtering |

---

## Interactive Audit Dashboard (Streamlit + Plotly)

[![Coursera Catalog Sensitivity Streamlit Dashboard](https://raw.githubusercontent.com/yuslama/bi-analytics-dashboards/main/screenshots/coursera-streamlit-sensitivity.png)](https://github.com/yuslama/bi-analytics-dashboards)

*Interactive Streamlit + Plotly mean-vs.-median and log-scale IQR sensitivity explorer published in [bi-analytics-dashboards](https://github.com/yuslama/bi-analytics-dashboards).*

---

## Pipeline Architecture

```mermaid
flowchart LR
  CSV["CourseraDataset-Clean.csv<br/>(8,370 pooled rows)"] --> DEDUP["analysis.py<br/>(URL Deduplication → 6,093 Unique Courses)"]
  DEDUP --> SENS["Sensitivity Engine<br/>(Pooled vs. Unique, Median, Top-1% Trim & Provider Splits)"]
  SENS --> CLI["cli.py & reporting.py<br/>(Text / JSON / Markdown / Filter-Aware Summaries)"]
  SENS --> TESTS["tests/test_coursera_eda.py<br/>(14/14 Pytest Passing)"]
```

---

## Repository Structure

```text
coursera-analysis-EDA/
├── CourseraDataset-Clean.csv       # Cleaned Coursera catalog snapshot (8,370 pooled rows)
├── coursera_analysis.ipynb         # Original exploratory notebook (preserved unchanged)
├── pyproject.toml                  # Project dependencies, pytest & ruff configuration
├── uv.lock                         # Locked Python environment dependencies
├── src/coursera_eda/
│   ├── __init__.py
│   ├── analysis.py                 # Deduplication, skew sensitivity, top-1% trim & provider reversals
│   ├── cli.py                      # Filter-aware CLI (--provider, --level, --pooled, --trim-top-1pct)
│   └── reporting.py                # Sanitized Markdown & accessible summary renderers
└── tests/
    └── test_coursera_eda.py        # 14 unit, reconciliation & synthetic 6-course fixture tests
```

---

## Quickstart & Reproducibility

```bash
# 1. Run all 14 pytest verification tests
uv run pytest

# 2. Run full catalog audit summary (text or JSON)
uv run python -m coursera_eda.cli
uv run python -m coursera_eda.cli --json

# 3. Inspect filter-aware & top-1% trimmed Markdown summaries
uv run python -m coursera_eda.cli --format markdown --trim-top-1pct
uv run python -m coursera_eda.cli --level "Beginner level" --level "Advanced level" --format markdown

# 4. Run offline on the built-in synthetic 6-course fixture
uv run python -m coursera_eda.cli --synthetic
```

---

## Scope & Limitations

- **Reviews are not enrollments or learner demand:** Review counts are an unnormalized engagement proxy without course launch dates, exposure time, enrollment counts, or completion rates. This audit explicitly avoids claiming `5×` learner demand.
- **Upstream cleaning boundary:** The transition from raw `CourseraDataset-Unclean.csv` (`9,595` rows) to `CourseraDataset-Clean.csv` (`8,370` rows) dropped `87` short/textual-duration rows with null `Schedule` values without a preserved upstream cleaning script.
- **Privacy & naming hygiene:** Summary outputs and reports omit individual instructor names.
