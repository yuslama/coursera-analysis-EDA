"""Sanitized CLI runner for Coursera EDA, sensitivity, and filter-aware reporting."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .analysis import (
    PREDECLARED_TOP_ONE_PERCENT_EXCLUSION,
    FilterSpec,
    analyze_coursera_dataset,
    build_filter_aware_summary,
    build_synthetic_six_course_fixture,
    load_coursera_csv,
)
from .reporting import render_accessible_html_summary, render_markdown_summary


def _format_ratio(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}x"


def _format_corr(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.6f}"


def _format_pct(value: float | None) -> str:
    return "undefined" if value is None else f"{value:+.2f}%"


def _to_serializable(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def render_text_report(report: dict[str, Any]) -> str:
    """Render a concise, PII-free summary of reconciliation, level stats, and sensitivity."""
    rec = report["reconciliation"]
    rule = report["predeclared_trimming_rule"]
    lines = [
        f"Dataset: {report['dataset_label']}",
        f"Predeclared exclusion: {rule.label} (predeclared={rule.predeclared})",
        (
            f"Reconciliation: pooled_rows={rec.pooled_rows}, "
            f"exact_duplicates={rec.exact_duplicate_rows}, "
            f"unique_course_urls={rec.unique_course_urls}, "
            f"multi_keyword_courses={rec.multi_keyword_course_count} "
            f"(+{rec.multi_keyword_extra_rows} rows)"
        ),
        (
            f"Missing values preserved: Modules={rec.missing_values['Modules']}, "
            f"Instructor={rec.missing_values['Instructor']} | "
            f"Zero ratings={rec.zero_rating_rows}, Zero reviews={rec.zero_review_rows}"
        ),
    ]

    for scope_key, scope_label in (
        ("pooled", "Pooled"),
        ("deduplicated", "Deduplicated (Course Url)"),
    ):
        scope = report[scope_key]
        assoc_all = scope["associations_all"]
        assoc_pos = scope["associations_positive"]
        sens = scope["sensitivity"]
        tr_all = sens.trimmed_associations_all
        tr_pos = sens.trimmed_associations_positive
        lines.append(f"\n[{scope_label} | n={scope['rows']}]")
        lines.append(
            "  Associations (all rows): "
            f"n={assoc_all.sample_size}, Pearson={_format_corr(assoc_all.pearson_r)}, "
            f"Spearman={_format_corr(assoc_all.spearman_rho)}"
            + (f" ({assoc_all.undefined_reason})" if assoc_all.undefined_reason else "")
        )
        lines.append(
            "  Associations (Rating>0 & Reviews>0): "
            f"n={assoc_pos.sample_size}, Pearson={_format_corr(assoc_pos.pearson_r)}, "
            f"Spearman={_format_corr(assoc_pos.spearman_rho)}"
            + (f" ({assoc_pos.undefined_reason})" if assoc_pos.undefined_reason else "")
        )
        lines.append(
            "  Beginner/Advanced ratios: "
            f"mean={_format_ratio(scope['mean_ratio_beginner_vs_advanced'])}, "
            f"median={_format_ratio(scope['median_ratio_beginner_vs_advanced'])}"
        )
        for lvl in scope["levels"]:
            lines.append(
                f"    - {lvl.level}: n={lvl.count} ({lvl.share_pct:.2f}%), "
                f"mean={lvl.mean_reviews:.2f}, median={lvl.median_reviews:.1f}, "
                f"Q1={lvl.q1_reviews:.2f}, Q3={lvl.q3_reviews:.2f}, IQR={lvl.iqr_reviews:.2f}, "
                f"zeros={lvl.zero_review_count}"
            )
        lines.append(
            f"  Trimmed ({sens.trimming_rule.label} | cutoff<={sens.cutoff_reviews:.2f}, "
            f"n={sens.trimmed_count}/{sens.original_count}, excluded={sens.excluded_count}): "
            f"mean_ratio={_format_ratio(sens.trimmed_mean_ratio)} "
            f"({_format_pct(sens.mean_ratio_change_pct)}), "
            f"median_ratio={_format_ratio(sens.trimmed_median_ratio)}, "
            f"median_direction_agrees={sens.median_direction_agrees}"
        )
        lines.append(
            "  Trimmed associations (all): "
            f"n={tr_all.sample_size}, Pearson={_format_corr(tr_all.pearson_r)}, "
            f"Spearman={_format_corr(tr_all.spearman_rho)}"
            + (f" ({tr_all.undefined_reason})" if tr_all.undefined_reason else "")
        )
        lines.append(
            "  Trimmed associations (Rating>0 & Reviews>0): "
            f"n={tr_pos.sample_size}, Pearson={_format_corr(tr_pos.pearson_r)}, "
            f"Spearman={_format_corr(tr_pos.spearman_rho)}"
            + (f" ({tr_pos.undefined_reason})" if tr_pos.undefined_reason else "")
        )
        rev_mean = sum(1 for p in sens.provider_comparisons if p.mean_reverses_pooled)
        rev_med = sum(1 for p in sens.provider_comparisons if p.median_reverses_pooled)
        lines.append(
            f"  Within-provider (>=3 Beg & Adv): eligible={len(sens.provider_comparisons)}, "
            f"mean_reversals={rev_mean}, median_reversals={rev_med}"
        )
        for p in sens.provider_comparisons:
            p_pos = p.associations_positive
            lines.append(
                f"    * {p.provider} (n={p.total_courses}, Beg={p.beginner_count}, Adv={p.advanced_count}): "
                f"mean_ratio={_format_ratio(p.mean_ratio)}, median_ratio={_format_ratio(p.median_ratio)}, "
                f"rev_mean={p.mean_reverses_pooled}, rev_med={p.median_reverses_pooled}, "
                f"pos_r={_format_corr(p_pos.pearson_r)}, pos_rho={_format_corr(p_pos.spearman_rho)}"
            )

    decision = report.get("decision_recommendation")
    if decision is not None:
        lines.append("\n[Decision Recommendation]")
        lines.append(f"  {decision.headline}")
        lines.append(f"  {decision.reversal_explanation}")
        lines.append("  Extra data needed before catalog expansion:")
        for item in decision.required_additional_data:
            lines.append(f"    - {item}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Coursera EDA checks.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("CourseraDataset-Clean.csv"),
        help="Path to the Coursera clean CSV snapshot.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on the six-course synthetic fixture instead of a CSV file.",
    )
    parser.add_argument(
        "--keyword",
        type=str,
        default=None,
        help="Filter summary to a single subject Keyword (applied before deduplication).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Filter summary to a single provider (Offered By).",
    )
    parser.add_argument(
        "--level",
        action="append",
        default=None,
        help="Filter summary to one or more Level values (repeatable).",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Use pooled rows instead of deduplicated Course Url in filter-aware summary views.",
    )
    parser.add_argument(
        "--trim-top-1pct",
        action="store_true",
        help="Apply the predeclared top-1% review exclusion in filter-aware summary views.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "markdown", "html"),
        default="text",
        help="Output format (markdown/html render the filter-aware accessible summary table).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Shorthand for --format json.",
    )
    args = parser.parse_args(argv)
    output_format = "json" if args.json else args.format

    if args.synthetic:
        df = build_synthetic_six_course_fixture()
        label = "Synthetic six-course fixture (simulation)"
    else:
        df = load_coursera_csv(args.csv)
        label = str(args.csv)

    has_filter_flags = any(
        [
            args.keyword is not None,
            args.provider is not None,
            args.level is not None,
            args.pooled,
            args.trim_top_1pct,
        ]
    )

    report = analyze_coursera_dataset(df, dataset_label=label)
    if has_filter_flags or output_format in ("markdown", "html"):
        filter_spec = FilterSpec(
            deduplicate=not args.pooled,
            keyword=args.keyword,
            provider=args.provider,
            levels=tuple(args.level) if args.level else None,
            apply_predeclared_trim=args.trim_top_1pct,
            trim_quantile=PREDECLARED_TOP_ONE_PERCENT_EXCLUSION.quantile,
        )
        summary = build_filter_aware_summary(df, filter_spec=filter_spec)
        recommendation = report["decision_recommendation"]
        if output_format == "html":
            print(render_accessible_html_summary(summary, recommendation=recommendation))
        elif output_format == "markdown":
            print(render_markdown_summary(summary, recommendation=recommendation))
        elif output_format == "json":
            print(
                json.dumps(
                    {
                        "dataset_label": label,
                        "filtered_summary": _to_serializable(summary),
                        "decision_recommendation": _to_serializable(recommendation),
                    },
                    indent=2,
                )
            )
        else:
            print(render_markdown_summary(summary, recommendation=recommendation))
        return 0

    if output_format == "json":
        print(json.dumps(_to_serializable(report), indent=2))
    else:
        print(render_text_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
