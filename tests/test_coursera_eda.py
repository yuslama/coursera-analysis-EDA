"""Verification tests covering synthetic fixture, failure cases, filters, and source reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from coursera_eda import (
    PREDECLARED_TOP_ONE_PERCENT_EXCLUSION,
    FilterSpec,
    analyze_coursera_dataset,
    build_filter_aware_summary,
    build_synthetic_six_course_fixture,
    clear_filters,
    compare_within_providers,
    compute_associations,
    deduplicate_courses,
    load_coursera_csv,
    reconcile_courses,
    render_accessible_html_summary,
    render_markdown_summary,
    run_sensitivity_analysis,
    summarize_by_level,
    validate_dataset,
)
from coursera_eda.analysis import ADVANCED_LEVEL, BEGINNER_LEVEL, compute_level_ratios
from coursera_eda.cli import main as cli_main
from coursera_eda.cli import render_text_report

CLEAN_CSV_PATH = Path(__file__).resolve().parents[1] / "CourseraDataset-Clean.csv"


def test_synthetic_six_course_fixture_deduplication_and_zeros() -> None:
    """T1 & T4: multi-keyword course counts once; zero-review course stays in summary."""
    raw_df = build_synthetic_six_course_fixture()
    rec = reconcile_courses(raw_df)

    assert rec.pooled_rows == 7
    assert rec.unique_course_urls == 6
    assert rec.multi_keyword_course_count == 1
    assert rec.multi_keyword_extra_rows == 1
    assert rec.zero_review_rows == 1
    assert rec.missing_values["Modules"] == 1
    assert rec.missing_values["Instructor"] == 1

    dedup_df = deduplicate_courses(raw_df)
    assert len(dedup_df) == 6

    summaries = {s.level: s for s in summarize_by_level(dedup_df)}
    beginner = summaries[BEGINNER_LEVEL]
    assert beginner.count == 3
    assert beginner.zero_review_count == 1
    assert beginner.median_reviews == pytest.approx(100.0)
    assert beginner.mean_reviews == pytest.approx(50100.0 / 3.0)
    assert beginner.q1_reviews == pytest.approx(50.0)
    assert beginner.q3_reviews == pytest.approx(25050.0)
    assert beginner.iqr_reviews == pytest.approx(25000.0)


def test_synthetic_constant_ratings_and_outlier_reversal() -> None:
    """T3 & T4: constant rating gives undefined correlation; removing outlier reverses mean order."""
    dedup_df = deduplicate_courses(build_synthetic_six_course_fixture())

    assoc = compute_associations(dedup_df)
    assert assoc.sample_size == 6
    assert assoc.pearson_r is None
    assert assoc.spearman_rho is None
    assert assoc.undefined_reason == "constant Rating values"

    # Without outlier C2 (50,000), Beginner mean drops from 16,700 to 50 < Advanced 300.
    sens = run_sensitivity_analysis(dedup_df, trim_quantile=0.80, min_per_level=1)
    assert sens.original_count == 6
    assert sens.trimmed_count == 5
    assert sens.excluded_count == 1
    assert sens.original_mean_ratio is not None and sens.original_mean_ratio > 1.0
    assert sens.trimmed_mean_ratio is not None and sens.trimmed_mean_ratio < 1.0
    assert sens.mean_ratio_change_pct is not None and sens.mean_ratio_change_pct < -90.0
    assert sens.original_median_ratio is not None and sens.original_median_ratio < 1.0
    assert sens.trimmed_median_ratio is not None and sens.trimmed_median_ratio < 1.0
    assert sens.median_direction_agrees is True
    assert sens.trimmed_associations_all.pearson_r is None
    assert sens.trimmed_associations_all.undefined_reason == "constant Rating values"
    assert len(sens.provider_comparisons) == 1
    prov = sens.provider_comparisons[0]
    assert prov.provider == "Provider One"
    assert prov.associations_all.pearson_r is None
    assert prov.associations_all.undefined_reason == "constant Rating values"


def test_synthetic_filter_aware_summary_and_clear_roundtrip() -> None:
    """T1 & T3: keyword filter matches multi-keyword course once; clearing restores sample."""
    raw_df = build_synthetic_six_course_fixture()

    # Course C1 is tagged with both 'Data Science' and 'Python'; both keyword views find it once.
    python_view = build_filter_aware_summary(raw_df, FilterSpec(keyword="Python"))
    assert python_view.displayed_count == 2  # C1 + C3
    assert python_view.zero_review_count == 1  # C3 kept explicitly
    assert python_view.mean_ratio_beginner_vs_advanced is None  # no Advanced course in Python
    assert "Keyword=Python" in python_view.caption

    ds_trimmed = build_filter_aware_summary(
        raw_df,
        FilterSpec(keyword="Data Science", apply_predeclared_trim=True),
    )
    assert ds_trimmed.base_sample_count == 3  # C1, C2, C5
    assert ds_trimmed.displayed_count == 2  # C2 outlier excluded
    assert ds_trimmed.excluded_by_trim == 1
    assert ds_trimmed.mean_ratio_beginner_vs_advanced == pytest.approx(100.0 / 300.0)
    assert any("reverses" in note.lower() for note in ds_trimmed.reversal_notes)

    restored_dedup = build_filter_aware_summary(raw_df, clear_filters(deduplicate=True))
    restored_pooled = build_filter_aware_summary(raw_df, clear_filters(deduplicate=False))
    assert restored_dedup.displayed_count == 6
    assert restored_pooled.displayed_count == 7
    assert "No active filters" in restored_dedup.caption


def test_missing_comparison_level_yields_no_ratio() -> None:
    """T2: missing comparison level returns None rather than raising or fabricating a ratio."""
    dedup_df = deduplicate_courses(build_synthetic_six_course_fixture())
    no_advanced = dedup_df[dedup_df["Level"] != ADVANCED_LEVEL].copy()

    summaries = summarize_by_level(no_advanced)
    mean_ratio, median_ratio = compute_level_ratios(summaries)
    assert mean_ratio is None
    assert median_ratio is None


@pytest.mark.parametrize(
    "mutator,expected_msg",
    [
        (lambda df: df.iloc[0:0], "empty"),
        (lambda df: df.drop(columns=["Course Url"]), "Missing required columns"),
        (lambda df: df.assign(**{"Number of Review": -1}), "negative"),
        (lambda df: df.assign(Rating=5.5), "within \\[0, 5\\]"),
        (lambda df: df.assign(Rating="invalid"), "non-numeric"),
    ],
)
def test_validation_failure_cases(mutator, expected_msg: str) -> None:
    """Failure cases: malformed inputs fail fast with explicit ValueError."""
    base = build_synthetic_six_course_fixture()
    bad_df = mutator(base)
    with pytest.raises(ValueError, match=expected_msg):
        validate_dataset(bad_df)


def test_missing_csv_raises_file_not_found(tmp_path: Path) -> None:
    """Failure case: loading a nonexistent CSV raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_coursera_csv(tmp_path / "does-not-exist.csv")


def test_invalid_trim_quantile_dedup_key_and_filter_failures() -> None:
    """Failure cases: invalid quantile, dedup key, provider threshold, and zero-match filters."""
    df = build_synthetic_six_course_fixture()
    with pytest.raises(ValueError, match="trim_quantile"):
        run_sensitivity_analysis(df, trim_quantile=1.0)
    with pytest.raises(ValueError, match="Unknown deduplication key"):
        deduplicate_courses(df, key_column="Nonexistent")
    with pytest.raises(ValueError, match="min_per_level"):
        compare_within_providers(df, min_per_level=0)
    with pytest.raises(ValueError, match="matched 0 courses"):
        build_filter_aware_summary(df, FilterSpec(provider="Nonexistent Provider"))
    with pytest.raises(ValueError, match="empty tuple"):
        build_filter_aware_summary(df, FilterSpec(levels=()))


def test_accessible_html_and_markdown_renderers() -> None:
    """Accessible summary renderers expose table semantics, denominators, and caveats."""
    raw_df = build_synthetic_six_course_fixture()
    report = analyze_coursera_dataset(raw_df, dataset_label="Synthetic simulation")
    summary = build_filter_aware_summary(raw_df, FilterSpec(apply_predeclared_trim=True))
    recommendation = report["decision_recommendation"]

    assert recommendation.leads_with_instability is True
    assert any("launch date" in item.lower() for item in recommendation.required_additional_data)
    assert any("enrollment" in item.lower() for item in recommendation.required_additional_data)

    html_out = render_accessible_html_summary(summary, recommendation=recommendation)
    assert "<table>" in html_out
    assert "<caption>" in html_out
    assert '<th scope="col">Level</th>' in html_out
    assert '<th scope="row">Beginner level</th>' in html_out
    assert "n=5 of 6 matched / 7 source rows" in html_out
    assert "constant Rating values" in html_out
    assert "Extra data required before catalog expansion" in html_out

    md_out = render_markdown_summary(summary, recommendation=recommendation)
    assert "**Caption**:" in md_out
    assert "| Beginner level |" in md_out
    assert "Instability First" in md_out


def test_cli_synthetic_modes_render_text_json_markdown_and_html(capsys) -> None:
    """CLI smoke tests across text, JSON, Markdown, and accessible HTML modes."""
    assert cli_main(["--synthetic"]) == 0
    text_out = capsys.readouterr().out
    assert "Synthetic six-course fixture" in text_out
    assert "Predeclared exclusion:" in text_out
    assert "constant Rating values" in text_out

    assert cli_main(["--synthetic", "--keyword", "Python", "--format", "html"]) == 0
    html_out = capsys.readouterr().out
    assert "<table>" in html_out
    assert "Keyword=Python" in html_out

    assert cli_main(["--synthetic", "--trim-top-1pct", "--format", "markdown"]) == 0
    md_out = capsys.readouterr().out
    assert "Top-1% review exclusion" in md_out

    assert cli_main(["--synthetic", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["predeclared_trimming_rule"]["quantile"] == pytest.approx(0.99)
    assert payload["decision_recommendation"]["leads_with_instability"] is True


@pytest.mark.skipif(not CLEAN_CSV_PATH.is_file(), reason="Clean Coursera CSV snapshot not present")
def test_clean_snapshot_reconciliation_sensitivity_and_filters() -> None:
    """T1-T4 on CourseraDataset-Clean.csv: verify pooled, trimmed, within-provider, and filters."""
    df = load_coursera_csv(CLEAN_CSV_PATH)
    report = analyze_coursera_dataset(df, dataset_label="CourseraDataset-Clean.csv")

    assert report["predeclared_trimming_rule"] == PREDECLARED_TOP_ONE_PERCENT_EXCLUSION

    rec = report["reconciliation"]
    assert rec.pooled_rows == 8370
    assert rec.exact_duplicate_rows == 0
    assert rec.unique_course_urls == 6093
    assert rec.unique_url_keyword_pairs == 8370
    assert rec.multi_keyword_course_count == 1608
    assert rec.multi_keyword_extra_rows == 2277
    assert rec.missing_values["Modules"] == 33
    assert rec.missing_values["Instructor"] == 88
    assert rec.zero_rating_rows == 1163
    assert rec.zero_review_rows == 1163
    assert rec.zero_rating_and_review_rows == 1163

    # Pooled reconciliation against original notebook outputs
    pooled = report["pooled"]
    assert pooled["associations_all"].pearson_r == pytest.approx(0.09105919146516471, abs=1e-9)
    assert pooled["associations_all"].spearman_rho == pytest.approx(0.473366, abs=1e-4)
    pooled_sens = pooled["sensitivity"]
    assert pooled_sens.trimmed_associations_all.pearson_r == pytest.approx(0.176739, abs=1e-4)
    assert pooled_sens.trimmed_associations_positive.pearson_r == pytest.approx(0.106813, abs=1e-4)
    pooled_levels = {s.level: s for s in pooled["levels"]}
    assert pooled_levels[BEGINNER_LEVEL].count == 4871
    assert pooled_levels[BEGINNER_LEVEL].mean_reviews == pytest.approx(2539.64483678916, abs=1e-4)
    assert pooled_levels[BEGINNER_LEVEL].median_reviews == pytest.approx(209.0)
    assert pooled_levels[ADVANCED_LEVEL].count == 262
    assert pooled_levels[ADVANCED_LEVEL].mean_reviews == pytest.approx(500.4541984732824, abs=1e-4)
    assert pooled_levels[ADVANCED_LEVEL].median_reviews == pytest.approx(182.0)

    # Deduplicated reconciliation, T3 trimming, and within-provider correlations/reversals
    dedup = report["deduplicated"]
    assert dedup["rows"] == 6093
    dedup_levels = {s.level: s for s in dedup["levels"]}
    assert dedup_levels[BEGINNER_LEVEL].count == 3507
    assert dedup_levels[BEGINNER_LEVEL].mean_reviews == pytest.approx(1569.104933, abs=1e-3)
    assert dedup_levels[BEGINNER_LEVEL].median_reviews == pytest.approx(127.0)
    assert dedup_levels[ADVANCED_LEVEL].count == 187
    assert dedup_levels[ADVANCED_LEVEL].mean_reviews == pytest.approx(426.871658, abs=1e-3)
    assert dedup_levels[ADVANCED_LEVEL].median_reviews == pytest.approx(112.0)

    sens = dedup["sensitivity"]
    assert sens.original_count == 6093
    assert sens.trimmed_count == 6032
    assert sens.excluded_count == 61
    assert sens.trimmed_mean_ratio is not None and sens.trimmed_mean_ratio < sens.original_mean_ratio
    assert sens.mean_ratio_change_pct == pytest.approx(-46.363, abs=0.05)
    assert sens.trimmed_associations_all.pearson_r == pytest.approx(0.201093, abs=1e-4)
    assert sens.trimmed_associations_positive.pearson_r == pytest.approx(0.109884, abs=1e-4)
    assert len(sens.provider_comparisons) == 17
    assert sum(1 for p in sens.provider_comparisons if p.mean_reverses_pooled) == 2
    assert sum(1 for p in sens.provider_comparisons if p.median_reverses_pooled) == 7
    assert all(p.associations_all.pearson_r is not None for p in sens.provider_comparisons)

    decision = report["decision_recommendation"]
    assert decision.leads_with_instability is True
    assert decision.provider_mean_reversal_count == 2
    assert decision.provider_median_reversal_count == 7

    # Filter-aware summary & clear-filters roundtrip on real snapshot
    health_trimmed = build_filter_aware_summary(
        df, FilterSpec(keyword="Health", apply_predeclared_trim=True)
    )
    assert health_trimmed.base_sample_count == 986
    assert health_trimmed.displayed_count == 976
    assert health_trimmed.excluded_by_trim == 10
    assert health_trimmed.median_ratio_beginner_vs_advanced is not None
    assert health_trimmed.median_ratio_beginner_vs_advanced < 1.0
    assert any("median ordering reverses" in note.lower() for note in health_trimmed.reversal_notes)

    restored = build_filter_aware_summary(df, clear_filters(deduplicate=True))
    assert restored.displayed_count == 6093
    assert restored.excluded_by_trim == 0

    rendered = render_text_report(report)
    assert "CourseraDataset-Clean.csv" in rendered
    assert "[Decision Recommendation]" in rendered
