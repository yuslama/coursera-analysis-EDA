"""Core data validation, deduplication, summary, filtering, and sensitivity analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Course Title",
    "Rating",
    "Level",
    "Schedule",
    "What you will learn",
    "Skill gain",
    "Modules",
    "Instructor",
    "Offered By",
    "Keyword",
    "Course Url",
    "Duration to complete (Approx.)",
    "Number of Review",
)

BEGINNER_LEVEL = "Beginner level"
ADVANCED_LEVEL = "Advanced level"


@dataclass(frozen=True)
class TrimmingRule:
    """Predeclared extreme-observation exclusion specification."""

    quantile: float
    label: str
    rationale: str
    predeclared: bool = True


PREDECLARED_TOP_ONE_PERCENT_EXCLUSION = TrimmingRule(
    quantile=0.99,
    label="Top-1% review exclusion (Number of Review <= P99)",
    rationale=(
        "Predeclared before inspecting sensitivity outputs to test whether extreme-volume "
        "courses dominate pooled level means."
    ),
    predeclared=True,
)


@dataclass(frozen=True)
class ReconciliationSummary:
    """Dataset reconciliation counts and duplicate/missing diagnostics."""

    pooled_rows: int
    exact_duplicate_rows: int
    unique_course_urls: int
    unique_course_titles: int
    unique_title_provider_pairs: int
    unique_url_keyword_pairs: int
    multi_keyword_course_count: int
    multi_keyword_extra_rows: int
    missing_values: dict[str, int]
    not_specified_counts: dict[str, int]
    zero_rating_rows: int
    zero_review_rows: int
    zero_rating_and_review_rows: int
    conflicting_fields_within_url: dict[str, int]


@dataclass(frozen=True)
class LevelSummary:
    """Aggregated review metrics for a single course difficulty level."""

    level: str
    count: int
    share_pct: float
    mean_reviews: float
    median_reviews: float
    q1_reviews: float
    q3_reviews: float
    iqr_reviews: float
    zero_review_count: int
    zero_review_pct: float


@dataclass(frozen=True)
class AssociationResult:
    """Pearson and Spearman correlations with explicit undefined handling."""

    sample_size: int
    pearson_r: float | None
    pearson_p: float | None
    spearman_rho: float | None
    spearman_p: float | None
    undefined_reason: str | None = None


@dataclass(frozen=True)
class ProviderComparison:
    """Within-provider comparison between Beginner and Advanced courses."""

    provider: str
    total_courses: int
    beginner_count: int
    beginner_mean: float
    beginner_median: float
    advanced_count: int
    advanced_mean: float
    advanced_median: float
    mean_ratio: float | None
    median_ratio: float | None
    mean_reverses_pooled: bool
    median_reverses_pooled: bool
    associations_all: AssociationResult
    associations_positive: AssociationResult


@dataclass(frozen=True)
class SensitivityResult:
    """Top-quantile trimmed summary and within-provider comparisons."""

    trimming_rule: TrimmingRule
    trim_quantile: float
    cutoff_reviews: float
    original_count: int
    trimmed_count: int
    excluded_count: int
    trimmed_levels: list[LevelSummary]
    original_mean_ratio: float | None
    trimmed_mean_ratio: float | None
    mean_ratio_change_pct: float | None
    original_median_ratio: float | None
    trimmed_median_ratio: float | None
    median_direction_agrees: bool | None
    trimmed_associations_all: AssociationResult
    trimmed_associations_positive: AssociationResult
    provider_comparisons: list[ProviderComparison]


@dataclass(frozen=True)
class FilterSpec:
    """Composable filter criteria for filter-aware summary tables."""

    deduplicate: bool = True
    keyword: str | None = None
    provider: str | None = None
    levels: tuple[str, ...] | None = None
    apply_predeclared_trim: bool = False
    trim_quantile: float = PREDECLARED_TOP_ONE_PERCENT_EXCLUSION.quantile


@dataclass(frozen=True)
class FilteredSummary:
    """Filter-aware summary with dynamic denominators, caption, and reversal flags."""

    filter_spec: FilterSpec
    caption: str
    source_rows: int
    matched_rows_before_dedup: int
    base_sample_count: int
    displayed_count: int
    excluded_by_trim: int
    trim_cutoff_reviews: float | None
    levels: list[LevelSummary]
    mean_ratio_beginner_vs_advanced: float | None
    median_ratio_beginner_vs_advanced: float | None
    associations_all: AssociationResult
    associations_positive: AssociationResult
    zero_review_count: int
    zero_review_pct: float
    missing_modules_count: int
    missing_instructor_count: int
    reversal_notes: list[str]


@dataclass(frozen=True)
class DecisionRecommendation:
    """Decision-rule evaluation covering ratio shift, reversals, and missing data."""

    leads_with_instability: bool
    headline: str
    pooled_mean_ratio: float | None
    dedup_mean_ratio: float | None
    dedup_trimmed_mean_ratio: float | None
    dedup_mean_ratio_change_pct: float | None
    dedup_median_ratio: float | None
    dedup_trimmed_median_ratio: float | None
    median_direction_agrees: bool | None
    eligible_provider_count: int
    provider_mean_reversal_count: int
    provider_median_reversal_count: int
    provider_mean_reversals: tuple[str, ...]
    provider_median_reversals: tuple[str, ...]
    reversal_explanation: str
    required_additional_data: tuple[str, ...]


def clear_filters(deduplicate: bool = True) -> FilterSpec:
    """Return an unfiltered FilterSpec that restores the original sample."""
    return FilterSpec(deduplicate=deduplicate)


def load_coursera_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a Coursera CSV snapshot from disk."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Coursera CSV input not found: {path}")
    df = pd.read_csv(path)
    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required schema, non-empty rows, and numeric review/rating fields."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input dataset is empty; at least one course row is required.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    validated = df.copy()
    for numeric_col in ("Rating", "Number of Review", "Duration to complete (Approx.)"):
        converted = pd.to_numeric(validated[numeric_col], errors="coerce")
        if converted.isna().any():
            bad_count = int(converted.isna().sum())
            raise ValueError(
                f"Column '{numeric_col}' contains {bad_count} non-numeric or missing value(s)."
            )
        validated[numeric_col] = converted

    if (validated["Number of Review"] < 0).any():
        raise ValueError("Column 'Number of Review' cannot contain negative values.")
    if (validated["Rating"] < 0).any() or (validated["Rating"] > 5).any():
        raise ValueError("Column 'Rating' must fall within [0, 5].")

    return validated


def deduplicate_courses(
    df: pd.DataFrame,
    key_column: str = "Course Url",
) -> pd.DataFrame:
    """Collapse multi-keyword course rows to one record per unique course key."""
    validated = validate_dataset(df)
    if key_column not in validated.columns:
        raise ValueError(f"Unknown deduplication key column: {key_column}")
    return validated.drop_duplicates(subset=[key_column], keep="first").reset_index(drop=True)


def reconcile_courses(
    df: pd.DataFrame,
    key_column: str = "Course Url",
) -> ReconciliationSummary:
    """Reconcile row counts, missing values, zeros, and multi-keyword key duplication."""
    validated = validate_dataset(df)

    key_counts = validated[key_column].value_counts()
    dup_subset = validated[validated.duplicated(subset=[key_column], keep=False)]
    conflicting_fields: dict[str, int] = {}
    for col in validated.columns:
        if col in (key_column, "Keyword"):
            continue
        if not dup_subset.empty:
            varying = int(dup_subset.groupby(key_column)[col].nunique(dropna=False).gt(1).sum())
            if varying > 0:
                conflicting_fields[col] = varying

    not_specified_cols = ("Level", "Schedule", "What you will learn", "Skill gain")
    not_specified_counts = {
        col: int((validated[col].astype(str) == "Not specified").sum())
        for col in not_specified_cols
    }

    return ReconciliationSummary(
        pooled_rows=len(validated),
        exact_duplicate_rows=int(validated.duplicated().sum()),
        unique_course_urls=int(validated["Course Url"].nunique()),
        unique_course_titles=int(validated["Course Title"].nunique()),
        unique_title_provider_pairs=int(
            validated.drop_duplicates(subset=["Course Title", "Offered By"]).shape[0]
        ),
        unique_url_keyword_pairs=int(
            validated.drop_duplicates(subset=["Course Url", "Keyword"]).shape[0]
        ),
        multi_keyword_course_count=int((key_counts > 1).sum()),
        multi_keyword_extra_rows=int((key_counts - 1).sum()),
        missing_values={col: int(cnt) for col, cnt in validated.isnull().sum().items()},
        not_specified_counts=not_specified_counts,
        zero_rating_rows=int((validated["Rating"] == 0).sum()),
        zero_review_rows=int((validated["Number of Review"] == 0).sum()),
        zero_rating_and_review_rows=int(
            ((validated["Rating"] == 0) & (validated["Number of Review"] == 0)).sum()
        ),
        conflicting_fields_within_url=conflicting_fields,
    )


def summarize_by_level(df: pd.DataFrame) -> list[LevelSummary]:
    """Compute sample size, mean, median, quartiles, IQR, and zero counts by Level."""
    validated = validate_dataset(df)
    total = len(validated)
    summaries: list[LevelSummary] = []

    grouped = validated.groupby("Level", sort=True)["Number of Review"]
    for level_name, series in grouped:
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        count = int(series.count())
        zero_count = int((series == 0).sum())
        summaries.append(
            LevelSummary(
                level=str(level_name),
                count=count,
                share_pct=(count / total) * 100.0,
                mean_reviews=float(series.mean()),
                median_reviews=float(series.median()),
                q1_reviews=q1,
                q3_reviews=q3,
                iqr_reviews=q3 - q1,
                zero_review_count=zero_count,
                zero_review_pct=(zero_count / count) * 100.0,
            )
        )

    summaries.sort(key=lambda item: item.count, reverse=True)
    return summaries


def compute_level_ratios(
    summaries: list[LevelSummary],
    numerator_level: str = BEGINNER_LEVEL,
    denominator_level: str = ADVANCED_LEVEL,
) -> tuple[float | None, float | None]:
    """Compute mean and median ratios; returns None when a comparison level is absent."""
    by_level = {item.level: item for item in summaries}
    num = by_level.get(numerator_level)
    den = by_level.get(denominator_level)
    if num is None or den is None:
        return None, None

    mean_ratio = None if den.mean_reviews == 0 else num.mean_reviews / den.mean_reviews
    median_ratio = None if den.median_reviews == 0 else num.median_reviews / den.median_reviews
    return mean_ratio, median_ratio


def compute_associations(
    df: pd.DataFrame,
    exclude_zero_rating_or_reviews: bool = False,
) -> AssociationResult:
    """Compute Pearson and Spearman correlations, returning None when variance is zero."""
    validated = validate_dataset(df)
    subset = (
        validated[(validated["Rating"] > 0) & (validated["Number of Review"] > 0)]
        if exclude_zero_rating_or_reviews
        else validated
    )

    n = len(subset)
    if n < 2:
        return AssociationResult(
            sample_size=n,
            pearson_r=None,
            pearson_p=None,
            spearman_rho=None,
            spearman_p=None,
            undefined_reason="fewer than 2 comparable rows",
        )

    ratings = subset["Rating"].to_numpy(dtype=float)
    reviews = subset["Number of Review"].to_numpy(dtype=float)

    if np.ptp(ratings) == 0.0:
        return AssociationResult(
            sample_size=n,
            pearson_r=None,
            pearson_p=None,
            spearman_rho=None,
            spearman_p=None,
            undefined_reason="constant Rating values",
        )
    if np.ptp(reviews) == 0.0:
        return AssociationResult(
            sample_size=n,
            pearson_r=None,
            pearson_p=None,
            spearman_rho=None,
            spearman_p=None,
            undefined_reason="constant Number of Review values",
        )

    pearson_res = stats.pearsonr(ratings, reviews)
    spearman_res = stats.spearmanr(ratings, reviews)

    def _clean_float(val: float) -> float | None:
        return None if math.isnan(float(val)) else float(val)

    return AssociationResult(
        sample_size=n,
        pearson_r=_clean_float(pearson_res.statistic),
        pearson_p=_clean_float(pearson_res.pvalue),
        spearman_rho=_clean_float(spearman_res.statistic),
        spearman_p=_clean_float(spearman_res.pvalue),
    )


def compare_within_providers(
    df: pd.DataFrame,
    min_per_level: int = 3,
) -> list[ProviderComparison]:
    """Compare Beginner vs. Advanced reviews and correlations inside multi-level providers."""
    if min_per_level < 1:
        raise ValueError("min_per_level must be at least 1.")

    validated = validate_dataset(df)
    filtered = validated[validated["Level"].isin([BEGINNER_LEVEL, ADVANCED_LEVEL])]
    grouped = (
        filtered.groupby(["Offered By", "Level"])["Number of Review"]
        .agg(["count", "mean", "median"])
        .unstack("Level")
    )

    if (
        ("count", BEGINNER_LEVEL) not in grouped.columns
        or ("count", ADVANCED_LEVEL) not in grouped.columns
    ):
        return []

    both = grouped.dropna(subset=[("count", BEGINNER_LEVEL), ("count", ADVANCED_LEVEL)])
    eligible = both[
        (both[("count", BEGINNER_LEVEL)] >= min_per_level)
        & (both[("count", ADVANCED_LEVEL)] >= min_per_level)
    ]

    comparisons: list[ProviderComparison] = []
    for provider, row in eligible.iterrows():
        provider_str = str(provider)
        provider_df = validated[validated["Offered By"] == provider_str]
        beg_mean = float(row[("mean", BEGINNER_LEVEL)])
        beg_med = float(row[("median", BEGINNER_LEVEL)])
        adv_mean = float(row[("mean", ADVANCED_LEVEL)])
        adv_med = float(row[("median", ADVANCED_LEVEL)])
        mean_ratio = None if adv_mean == 0 else beg_mean / adv_mean
        median_ratio = None if adv_med == 0 else beg_med / adv_med

        comparisons.append(
            ProviderComparison(
                provider=provider_str,
                total_courses=len(provider_df),
                beginner_count=int(row[("count", BEGINNER_LEVEL)]),
                beginner_mean=beg_mean,
                beginner_median=beg_med,
                advanced_count=int(row[("count", ADVANCED_LEVEL)]),
                advanced_mean=adv_mean,
                advanced_median=adv_med,
                mean_ratio=mean_ratio,
                median_ratio=median_ratio,
                mean_reverses_pooled=beg_mean < adv_mean,
                median_reverses_pooled=beg_med < adv_med,
                associations_all=compute_associations(
                    provider_df, exclude_zero_rating_or_reviews=False
                ),
                associations_positive=compute_associations(
                    provider_df, exclude_zero_rating_or_reviews=True
                ),
            )
        )

    comparisons.sort(key=lambda item: item.beginner_count + item.advanced_count, reverse=True)
    return comparisons


def _resolve_trimming_rule(trim_quantile: float) -> TrimmingRule:
    if not 0.0 < trim_quantile < 1.0:
        raise ValueError("trim_quantile must be strictly between 0 and 1.")
    if math.isclose(trim_quantile, PREDECLARED_TOP_ONE_PERCENT_EXCLUSION.quantile):
        return PREDECLARED_TOP_ONE_PERCENT_EXCLUSION
    pct_removed = (1.0 - trim_quantile) * 100.0
    return TrimmingRule(
        quantile=trim_quantile,
        label=f"Top-{pct_removed:.1f}% review exclusion (Number of Review <= P{trim_quantile * 100:.0f})",
        rationale="Custom sensitivity trim quantile.",
        predeclared=False,
    )


def run_sensitivity_analysis(
    df: pd.DataFrame,
    trim_quantile: float = PREDECLARED_TOP_ONE_PERCENT_EXCLUSION.quantile,
    min_per_level: int = 3,
) -> SensitivityResult:
    """Apply predeclared top-quantile trimming and compare within-provider stability."""
    rule = _resolve_trimming_rule(trim_quantile)
    validated = validate_dataset(df)
    original_summaries = summarize_by_level(validated)
    original_mean_ratio, original_median_ratio = compute_level_ratios(original_summaries)

    cutoff = float(validated["Number of Review"].quantile(rule.quantile))
    trimmed_df = validated[validated["Number of Review"] <= cutoff].copy()
    trimmed_summaries = summarize_by_level(trimmed_df)
    trimmed_mean_ratio, trimmed_median_ratio = compute_level_ratios(trimmed_summaries)

    mean_ratio_change_pct: float | None = None
    if (
        original_mean_ratio is not None
        and trimmed_mean_ratio is not None
        and original_mean_ratio != 0
    ):
        mean_ratio_change_pct = (
            (trimmed_mean_ratio - original_mean_ratio) / original_mean_ratio
        ) * 100.0

    median_agrees: bool | None = None
    if original_median_ratio is not None and trimmed_median_ratio is not None:
        median_agrees = (original_median_ratio >= 1.0) == (trimmed_median_ratio >= 1.0)

    provider_comparisons = compare_within_providers(validated, min_per_level=min_per_level)

    return SensitivityResult(
        trimming_rule=rule,
        trim_quantile=rule.quantile,
        cutoff_reviews=cutoff,
        original_count=len(validated),
        trimmed_count=len(trimmed_df),
        excluded_count=len(validated) - len(trimmed_df),
        trimmed_levels=trimmed_summaries,
        original_mean_ratio=original_mean_ratio,
        trimmed_mean_ratio=trimmed_mean_ratio,
        mean_ratio_change_pct=mean_ratio_change_pct,
        original_median_ratio=original_median_ratio,
        trimmed_median_ratio=trimmed_median_ratio,
        median_direction_agrees=median_agrees,
        trimmed_associations_all=compute_associations(
            trimmed_df, exclude_zero_rating_or_reviews=False
        ),
        trimmed_associations_positive=compute_associations(
            trimmed_df, exclude_zero_rating_or_reviews=True
        ),
        provider_comparisons=provider_comparisons,
    )


def build_filter_aware_summary(
    df: pd.DataFrame,
    filter_spec: FilterSpec | None = None,
) -> FilteredSummary:
    """Filter courses without double-counting keywords, then compute denominators and caption."""
    spec = filter_spec if filter_spec is not None else clear_filters()
    rule = _resolve_trimming_rule(spec.trim_quantile)
    validated = validate_dataset(df)
    source_rows = len(validated)

    working = validated
    # Apply Keyword filter before Course Url deduplication so multi-keyword courses stay discoverable.
    if spec.keyword is not None:
        working = working[working["Keyword"] == spec.keyword]
    matched_rows_before_dedup = len(working)

    if spec.deduplicate and not working.empty:
        working = working.drop_duplicates(subset=["Course Url"], keep="first")

    if spec.provider is not None:
        working = working[working["Offered By"] == spec.provider]

    if spec.levels is not None:
        if len(spec.levels) == 0:
            raise ValueError("FilterSpec.levels cannot be an empty tuple; use None for all levels.")
        working = working[working["Level"].isin(spec.levels)]

    if working.empty:
        raise ValueError("Active filters matched 0 courses; broaden or clear filters.")

    base_sample_count = len(working)
    trim_cutoff: float | None = None
    excluded_by_trim = 0
    if spec.apply_predeclared_trim:
        trim_cutoff = float(working["Number of Review"].quantile(rule.quantile))
        trimmed = working[working["Number of Review"] <= trim_cutoff].copy()
        if trimmed.empty:
            raise ValueError("Trimming excluded every matching course; cannot build summary.")
        excluded_by_trim = base_sample_count - len(trimmed)
        working = trimmed

    levels = summarize_by_level(working)
    mean_ratio, median_ratio = compute_level_ratios(levels)
    assoc_all = compute_associations(working, exclude_zero_rating_or_reviews=False)
    assoc_pos = compute_associations(working, exclude_zero_rating_or_reviews=True)
    zero_review_count = int((working["Number of Review"] == 0).sum())
    displayed_count = len(working)

    active_parts: list[str] = []
    if spec.keyword is not None:
        active_parts.append(f"Keyword={spec.keyword}")
    if spec.provider is not None:
        active_parts.append(f"Provider={spec.provider}")
    if spec.levels is not None:
        active_parts.append(f"Levels={', '.join(spec.levels)}")
    if spec.apply_predeclared_trim and trim_cutoff is not None:
        active_parts.append(
            f"{rule.label} (cutoff<={trim_cutoff:,.2f}, excluded={excluded_by_trim})"
        )
    filter_desc = "; ".join(active_parts) if active_parts else "No active filters"
    dedup_desc = "unique Course Url" if spec.deduplicate else "pooled rows"
    caption = (
        f"Review volume by course level ({dedup_desc}; n={displayed_count:,} of "
        f"{base_sample_count:,} matched / {source_rows:,} source rows; {filter_desc}). "
        f"Zero-review courses retained explicitly (n={zero_review_count:,})."
    )

    reversal_notes: list[str] = []
    if mean_ratio is None or median_ratio is None:
        reversal_notes.append(
            "Beginner-to-Advanced ratio is undefined because at least one comparison level is absent "
            "or has a zero denominator in this filtered slice."
        )
    else:
        if mean_ratio < 1.0:
            reversal_notes.append(
                f"Mean ordering reverses in this slice (Beginner/Advanced mean ratio={mean_ratio:.2f}x < 1.0)."
            )
        if median_ratio < 1.0:
            reversal_notes.append(
                f"Median ordering reverses in this slice (Beginner/Advanced median ratio={median_ratio:.2f}x < 1.0)."
            )
        if (mean_ratio >= 1.0) != (median_ratio >= 1.0):
            reversal_notes.append(
                "Mean and median point in opposite directions, confirming right-tail skew."
            )

    return FilteredSummary(
        filter_spec=spec,
        caption=caption,
        source_rows=source_rows,
        matched_rows_before_dedup=matched_rows_before_dedup,
        base_sample_count=base_sample_count,
        displayed_count=displayed_count,
        excluded_by_trim=excluded_by_trim,
        trim_cutoff_reviews=trim_cutoff,
        levels=levels,
        mean_ratio_beginner_vs_advanced=mean_ratio,
        median_ratio_beginner_vs_advanced=median_ratio,
        associations_all=assoc_all,
        associations_positive=assoc_pos,
        zero_review_count=zero_review_count,
        zero_review_pct=(zero_review_count / displayed_count) * 100.0,
        missing_modules_count=int(working["Modules"].isna().sum()),
        missing_instructor_count=int(working["Instructor"].isna().sum()),
        reversal_notes=reversal_notes,
    )


def build_decision_recommendation(
    pooled_mean_ratio: float | None,
    dedup_sensitivity: SensitivityResult,
) -> DecisionRecommendation:
    """Apply the PRD measurement and decision rule to sensitivity and provider results."""
    mean_reversals = tuple(
        p.provider for p in dedup_sensitivity.provider_comparisons if p.mean_reverses_pooled
    )
    median_reversals = tuple(
        p.provider for p in dedup_sensitivity.provider_comparisons if p.median_reverses_pooled
    )
    eligible_count = len(dedup_sensitivity.provider_comparisons)

    trim_reverses_mean = (
        dedup_sensitivity.original_mean_ratio is not None
        and dedup_sensitivity.trimmed_mean_ratio is not None
        and (dedup_sensitivity.original_mean_ratio >= 1.0)
        != (dedup_sensitivity.trimmed_mean_ratio >= 1.0)
    )
    mean_median_disagree = (
        dedup_sensitivity.original_mean_ratio is not None
        and dedup_sensitivity.original_median_ratio is not None
        and (dedup_sensitivity.original_mean_ratio >= 1.0)
        != (dedup_sensitivity.original_median_ratio >= 1.0)
    )
    has_provider_reversals = bool(mean_reversals or median_reversals)
    leads_with_instability = trim_reverses_mean or mean_median_disagree or has_provider_reversals

    if leads_with_instability:
        headline = (
            "Instability warning: the apparent Beginner review advantage does not hold reliably "
            "after deduplication, predeclared top-1% trimming, and within-provider controls; "
            "do not expand catalog supply based on pooled review means alone."
        )
    else:
        headline = (
            "Directionally consistent but unnormalized: Beginner courses show higher reviews across "
            "trimming and eligible providers, yet course age and enrollment are still required "
            "before recommending catalog expansion."
        )

    explanation_parts: list[str] = []
    if pooled_mean_ratio is not None and dedup_sensitivity.original_mean_ratio is not None:
        explanation_parts.append(
            f"Deduplicating multi-keyword rows lowers the Beginner/Advanced mean ratio from "
            f"{pooled_mean_ratio:.2f}x (pooled) to {dedup_sensitivity.original_mean_ratio:.2f}x."
        )
    if (
        dedup_sensitivity.trimmed_mean_ratio is not None
        and dedup_sensitivity.mean_ratio_change_pct is not None
    ):
        explanation_parts.append(
            f"Applying the predeclared {dedup_sensitivity.trimming_rule.label} shifts the "
            f"deduplicated mean ratio to {dedup_sensitivity.trimmed_mean_ratio:.2f}x "
            f"({dedup_sensitivity.mean_ratio_change_pct:+.1f}%)."
        )
    if (
        dedup_sensitivity.original_median_ratio is not None
        and dedup_sensitivity.trimmed_median_ratio is not None
    ):
        explanation_parts.append(
            f"Deduplicated median ratio is {dedup_sensitivity.original_median_ratio:.2f}x "
            f"before trimming and {dedup_sensitivity.trimmed_median_ratio:.2f}x after trimming "
            f"(median direction agrees={dedup_sensitivity.median_direction_agrees})."
        )
    if eligible_count > 0:
        explanation_parts.append(
            f"Within the {eligible_count} providers offering both Beginner and Advanced courses "
            f"(>=3 each), mean ordering reverses in {len(mean_reversals)} provider(s) and median "
            f"ordering reverses in {len(median_reversals)} provider(s), illustrating provider-mix "
            "confounding (Simpson's paradox) where a few high-volume providers dominate the pooled mean."
        )
    elif trim_reverses_mean:
        explanation_parts.append(
            "Removing the extreme outlier reverses the Beginner/Advanced mean ordering completely, "
            "showing that one large course drove the apparent pooled advantage."
        )

    required_data = (
        "Course launch date / active exposure time (to normalize review velocity per month).",
        "Comparable learner enrollment counts per course (to measure review rate per enrollee).",
        "Course completion counts or completion rates (to distinguish signups from engagement).",
        "Upstream cleaning rationale for the 87 short-duration/null-schedule rows dropped between unclean and clean CSVs.",
        "Catalog promotion or featured placement history (to separate organic demand from merchandising).",
    )

    return DecisionRecommendation(
        leads_with_instability=leads_with_instability,
        headline=headline,
        pooled_mean_ratio=pooled_mean_ratio,
        dedup_mean_ratio=dedup_sensitivity.original_mean_ratio,
        dedup_trimmed_mean_ratio=dedup_sensitivity.trimmed_mean_ratio,
        dedup_mean_ratio_change_pct=dedup_sensitivity.mean_ratio_change_pct,
        dedup_median_ratio=dedup_sensitivity.original_median_ratio,
        dedup_trimmed_median_ratio=dedup_sensitivity.trimmed_median_ratio,
        median_direction_agrees=dedup_sensitivity.median_direction_agrees,
        eligible_provider_count=eligible_count,
        provider_mean_reversal_count=len(mean_reversals),
        provider_median_reversal_count=len(median_reversals),
        provider_mean_reversals=mean_reversals,
        provider_median_reversals=median_reversals,
        reversal_explanation=" ".join(explanation_parts),
        required_additional_data=required_data,
    )


def analyze_coursera_dataset(
    df: pd.DataFrame,
    dataset_label: str = "Coursera snapshot",
    trim_quantile: float = PREDECLARED_TOP_ONE_PERCENT_EXCLUSION.quantile,
    min_provider_per_level: int = 3,
) -> dict[str, Any]:
    """Run full reconciliation, level summaries, correlations, sensitivity, and decision rules."""
    validated = validate_dataset(df)
    reconciliation = reconcile_courses(validated)
    dedup_df = deduplicate_courses(validated)

    pooled_levels = summarize_by_level(validated)
    dedup_levels = summarize_by_level(dedup_df)
    pooled_ratios = compute_level_ratios(pooled_levels)
    dedup_ratios = compute_level_ratios(dedup_levels)

    pooled_sensitivity = run_sensitivity_analysis(
        validated,
        trim_quantile=trim_quantile,
        min_per_level=min_provider_per_level,
    )
    dedup_sensitivity = run_sensitivity_analysis(
        dedup_df,
        trim_quantile=trim_quantile,
        min_per_level=min_provider_per_level,
    )
    decision = build_decision_recommendation(pooled_ratios[0], dedup_sensitivity)

    return {
        "dataset_label": dataset_label,
        "predeclared_trimming_rule": dedup_sensitivity.trimming_rule,
        "reconciliation": reconciliation,
        "pooled": {
            "rows": len(validated),
            "levels": pooled_levels,
            "mean_ratio_beginner_vs_advanced": pooled_ratios[0],
            "median_ratio_beginner_vs_advanced": pooled_ratios[1],
            "associations_all": compute_associations(
                validated, exclude_zero_rating_or_reviews=False
            ),
            "associations_positive": compute_associations(
                validated, exclude_zero_rating_or_reviews=True
            ),
            "sensitivity": pooled_sensitivity,
        },
        "deduplicated": {
            "rows": len(dedup_df),
            "levels": dedup_levels,
            "mean_ratio_beginner_vs_advanced": dedup_ratios[0],
            "median_ratio_beginner_vs_advanced": dedup_ratios[1],
            "associations_all": compute_associations(
                dedup_df, exclude_zero_rating_or_reviews=False
            ),
            "associations_positive": compute_associations(
                dedup_df, exclude_zero_rating_or_reviews=True
            ),
            "sensitivity": dedup_sensitivity,
        },
        "decision_recommendation": decision,
        "measurement_caveats": [
            "Number of Review is a proxy metric without course age, exposure time, enrollment, or completion.",
            "Rows with Rating == 0.0 and Number of Review == 0 reflect unrated/unreviewed entries rather than low learner satisfaction.",
            "Missing Modules and Instructor fields are preserved rather than imputed or dropped.",
        ],
    }


def build_synthetic_six_course_fixture() -> pd.DataFrame:
    """Create six invented courses (seven rows via one overlapping keyword) for isolated testing."""
    rows = [
        {
            "Course Title": "Synthetic Foundations A",
            "Rating": 4.5,
            "Level": BEGINNER_LEVEL,
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic basics",
            "Skill gain": "Analysis",
            "Modules": "4 modules",
            "Instructor": "Instructor Alpha",
            "Offered By": "Provider One",
            "Keyword": "Data Science",
            "Course Url": "https://example.invalid/courses/c1",
            "Duration to complete (Approx.)": 10.0,
            "Number of Review": 100,
        },
        {
            "Course Title": "Synthetic Foundations A",
            "Rating": 4.5,
            "Level": BEGINNER_LEVEL,
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic basics",
            "Skill gain": "Analysis",
            "Modules": "4 modules",
            "Instructor": "Instructor Alpha",
            "Offered By": "Provider One",
            "Keyword": "Python",
            "Course Url": "https://example.invalid/courses/c1",
            "Duration to complete (Approx.)": 10.0,
            "Number of Review": 100,
        },
        {
            "Course Title": "Synthetic Mega Outlier B",
            "Rating": 4.5,
            "Level": BEGINNER_LEVEL,
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic scale",
            "Skill gain": "Python",
            "Modules": "6 modules",
            "Instructor": "Instructor Beta",
            "Offered By": "Provider One",
            "Keyword": "Data Science",
            "Course Url": "https://example.invalid/courses/c2",
            "Duration to complete (Approx.)": 12.0,
            "Number of Review": 50000,
        },
        {
            "Course Title": "Synthetic Zero-Review C",
            "Rating": 4.5,
            "Level": BEGINNER_LEVEL,
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic zero review case",
            "Skill gain": "SQL",
            "Modules": "3 modules",
            "Instructor": "Instructor Gamma",
            "Offered By": "Provider Two",
            "Keyword": "Python",
            "Course Url": "https://example.invalid/courses/c3",
            "Duration to complete (Approx.)": 5.0,
            "Number of Review": 0,
        },
        {
            "Course Title": "Synthetic Intermediate D",
            "Rating": 4.5,
            "Level": "Intermediate level",
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic mid tier",
            "Skill gain": "Statistics",
            "Modules": "5 modules",
            "Instructor": "Instructor Delta",
            "Offered By": "Provider One",
            "Keyword": "Business",
            "Course Url": "https://example.invalid/courses/c4",
            "Duration to complete (Approx.)": 15.0,
            "Number of Review": 200,
        },
        {
            "Course Title": "Synthetic Advanced E",
            "Rating": 4.5,
            "Level": ADVANCED_LEVEL,
            "Schedule": "Flexible schedule",
            "What you will learn": "Synthetic advanced tier",
            "Skill gain": "Systems",
            "Modules": "8 modules",
            "Instructor": "Instructor Epsilon",
            "Offered By": "Provider One",
            "Keyword": "Data Science",
            "Course Url": "https://example.invalid/courses/c5",
            "Duration to complete (Approx.)": 20.0,
            "Number of Review": 300,
        },
        {
            "Course Title": "Synthetic Unspecified F",
            "Rating": 4.5,
            "Level": "Not specified",
            "Schedule": "Not specified",
            "What you will learn": "Not specified",
            "Skill gain": "Not specified",
            "Modules": None,
            "Instructor": None,
            "Offered By": "Provider Two",
            "Keyword": "Health",
            "Course Url": "https://example.invalid/courses/c6",
            "Duration to complete (Approx.)": 8.0,
            "Number of Review": 40,
        },
    ]
    return pd.DataFrame(rows)
