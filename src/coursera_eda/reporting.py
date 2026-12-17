"""Sanitized Markdown and accessible HTML summary table renderers."""

from __future__ import annotations

import html

from .analysis import AssociationResult, DecisionRecommendation, FilteredSummary


def _fmt_ratio(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}x"


def _fmt_assoc(assoc: AssociationResult) -> str:
    if assoc.undefined_reason is not None:
        return f"undefined ({assoc.undefined_reason}; n={assoc.sample_size:,})"
    pearson = "undefined" if assoc.pearson_r is None else f"{assoc.pearson_r:.6f}"
    spearman = "undefined" if assoc.spearman_rho is None else f"{assoc.spearman_rho:.6f}"
    return f"Pearson r={pearson}, Spearman rho={spearman} (n={assoc.sample_size:,})"


def render_markdown_summary(
    summary: FilteredSummary,
    recommendation: DecisionRecommendation | None = None,
) -> str:
    """Render a sanitized filter-aware Markdown summary table with dynamic denominators."""
    lines = [
        f"**Caption**: {summary.caption}",
        "",
        "| Level | Courses (n) | Share | Mean Reviews | Median | Q1 | Q3 | IQR | Zero-Review Courses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lvl in summary.levels:
        lines.append(
            f"| {lvl.level} | {lvl.count:,} | {lvl.share_pct:.2f}% | "
            f"{lvl.mean_reviews:,.2f} | {lvl.median_reviews:,.1f} | "
            f"{lvl.q1_reviews:,.2f} | {lvl.q3_reviews:,.2f} | {lvl.iqr_reviews:,.2f} | "
            f"{lvl.zero_review_count:,} ({lvl.zero_review_pct:.1f}%) |"
        )

    lines.extend(
        [
            "",
            (
                f"- **Beginner / Advanced ratios**: mean `{_fmt_ratio(summary.mean_ratio_beginner_vs_advanced)}`, "
                f"median `{_fmt_ratio(summary.median_ratio_beginner_vs_advanced)}`"
            ),
            f"- **Associations (all matched rows)**: {_fmt_assoc(summary.associations_all)}",
            f"- **Associations (Rating > 0 & Reviews > 0)**: {_fmt_assoc(summary.associations_positive)}",
            (
                f"- **Preserved missing metadata**: Modules={summary.missing_modules_count:,}, "
                f"Instructor={summary.missing_instructor_count:,}"
            ),
        ]
    )

    if summary.reversal_notes:
        lines.append("- **Reversal / edge-case notes**:")
        for note in summary.reversal_notes:
            lines.append(f"  - {note}")

    if recommendation is not None:
        lines.extend(
            [
                "",
                f"### Decision Summary ({'Instability First' if recommendation.leads_with_instability else 'Directional'})",
                recommendation.headline,
                "",
                recommendation.reversal_explanation,
                "",
                "**Extra data required before catalog expansion**:",
            ]
        )
        for item in recommendation.required_additional_data:
            lines.append(f"- {item}")

    return "\n".join(lines)


def render_accessible_html_summary(
    summary: FilteredSummary,
    recommendation: DecisionRecommendation | None = None,
) -> str:
    """Render a semantic, accessible HTML summary table with caption and headers."""
    esc = html.escape
    rows_html: list[str] = []
    for lvl in summary.levels:
        rows_html.append(
            "      <tr>"
            f'<th scope="row">{esc(lvl.level)}</th>'
            f"<td>{lvl.count:,}</td>"
            f"<td>{lvl.share_pct:.2f}%</td>"
            f"<td>{lvl.mean_reviews:,.2f}</td>"
            f"<td>{lvl.median_reviews:,.1f}</td>"
            f"<td>{lvl.q1_reviews:,.2f}</td>"
            f"<td>{lvl.q3_reviews:,.2f}</td>"
            f"<td>{lvl.iqr_reviews:,.2f}</td>"
            f"<td>{lvl.zero_review_count:,} ({lvl.zero_review_pct:.1f}%)</td>"
            "</tr>"
        )

    notes_html = ""
    if summary.reversal_notes:
        items = "".join(f"<li>{esc(note)}</li>" for note in summary.reversal_notes)
        notes_html = f'\n  <div role="note" aria-label="Reversal notes"><ul>{items}</ul></div>'

    rec_html = ""
    if recommendation is not None:
        req_items = "".join(
            f"<li>{esc(item)}</li>" for item in recommendation.required_additional_data
        )
        rec_html = (
            '\n  <aside aria-label="Decision recommendation">'
            f"\n    <h3>{esc(recommendation.headline)}</h3>"
            f"\n    <p>{esc(recommendation.reversal_explanation)}</p>"
            "\n    <h4>Extra data required before catalog expansion</h4>"
            f"\n    <ul>{req_items}</ul>"
            "\n  </aside>"
        )

    return (
        '<section aria-label="Coursera filter-aware review summary">\n'
        "  <table>\n"
        f"    <caption>{esc(summary.caption)}</caption>\n"
        "    <thead>\n"
        "      <tr>"
        '<th scope="col">Level</th>'
        '<th scope="col">Courses (n)</th>'
        '<th scope="col">Share</th>'
        '<th scope="col">Mean Reviews</th>'
        '<th scope="col">Median</th>'
        '<th scope="col">Q1</th>'
        '<th scope="col">Q3</th>'
        '<th scope="col">IQR</th>'
        '<th scope="col">Zero-Review Courses</th>'
        "</tr>\n"
        "    </thead>\n"
        "    <tbody>\n"
        + "\n".join(rows_html)
        + "\n    </tbody>\n"
        "  </table>\n"
        '  <dl aria-label="Summary diagnostics">\n'
        f"    <dt>Beginner / Advanced Ratios</dt><dd>Mean: {esc(_fmt_ratio(summary.mean_ratio_beginner_vs_advanced))}; "
        f"Median: {esc(_fmt_ratio(summary.median_ratio_beginner_vs_advanced))}</dd>\n"
        f"    <dt>Associations (All Rows)</dt><dd>{esc(_fmt_assoc(summary.associations_all))}</dd>\n"
        f"    <dt>Associations (Positive Rating and Reviews)</dt><dd>{esc(_fmt_assoc(summary.associations_positive))}</dd>\n"
        f"    <dt>Preserved Missing Metadata</dt><dd>Modules: {summary.missing_modules_count:,}; "
        f"Instructor: {summary.missing_instructor_count:,}</dd>\n"
        "  </dl>"
        f"{notes_html}"
        f"{rec_html}\n"
        "</section>"
    )
