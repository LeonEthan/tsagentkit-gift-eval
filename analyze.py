#!/usr/bin/env python3
"""
Analyze GIFT-Eval benchmark results.

Usage:
    python analyze.py --results-file ./results/all_results.csv
"""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def calculate_overall_score(df: pd.DataFrame) -> dict:
    """Calculate overall performance score."""
    mase = df["eval_metrics/MASE[0.5]"]
    smape = df["eval_metrics/sMAPE[0.5]"]
    crps = df["eval_metrics/mean_weighted_sum_quantile_loss"]

    return {
        "MASE_mean": mase.mean(),
        "MASE_median": mase.median(),
        "sMAPE_mean": smape.mean(),
        "sMAPE_median": smape.median(),
        "CRPS_mean": crps.mean(),
        "CRPS_median": crps.median(),
    }


def generate_report(df: pd.DataFrame, output_path: Path) -> str:
    """Generate analysis report."""
    lines = []
    lines.append("=" * 70)
    lines.append("TSAgentKit GIFT-Eval Analysis Report")
    lines.append("=" * 70)
    lines.append("")

    # Overall stats
    lines.append("OVERALL PERFORMANCE")
    lines.append("-" * 70)
    score = calculate_overall_score(df)
    for metric, value in score.items():
        lines.append(f"  {metric}: {value:.4f}")
    lines.append(f"\nTotal datasets: {len(df)}")
    lines.append("")

    # Best/worst
    lines.append("TOP 5 PERFORMING (by CRPS)")
    lines.append("-" * 70)
    best = df.nsmallest(5, "eval_metrics/mean_weighted_sum_quantile_loss")
    for _, row in best.iterrows():
        lines.append(
            f"  {row['dataset']}: "
            f"CRPS={row['eval_metrics/mean_weighted_sum_quantile_loss']:.4f}, "
            f"MASE={row['eval_metrics/MASE[0.5]']:.4f}"
        )
    lines.append("")

    lines.append("WORST 5 PERFORMING (by CRPS)")
    lines.append("-" * 70)
    worst = df.nlargest(5, "eval_metrics/mean_weighted_sum_quantile_loss")
    for _, row in worst.iterrows():
        lines.append(
            f"  {row['dataset']}: "
            f"CRPS={row['eval_metrics/mean_weighted_sum_quantile_loss']:.4f}, "
            f"MASE={row['eval_metrics/MASE[0.5]']:.4f}"
        )
    lines.append("")

    # By domain
    lines.append("PERFORMANCE BY DOMAIN")
    lines.append("-" * 70)
    domain_stats = df.groupby("domain").agg({
        "eval_metrics/MASE[0.5]": ["mean", "count"],
        "eval_metrics/mean_weighted_sum_quantile_loss": "mean",
    }).round(4)
    lines.append(domain_stats.to_string())
    lines.append("")

    # All results
    lines.append("ALL RESULTS")
    lines.append("-" * 70)
    for _, row in df.iterrows():
        lines.append(
            f"{row['dataset']}: "
            f"MASE={row['eval_metrics/MASE[0.5]']:.4f}, "
            f"CRPS={row['eval_metrics/mean_weighted_sum_quantile_loss']:.4f}"
        )
    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze GIFT-Eval results")
    parser.add_argument("--results-file", type=str, default="./results/all_results.csv")
    parser.add_argument("--output-path", type=str, default="./results")

    args = parser.parse_args()

    results_file = Path(args.results_file)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    if not results_file.exists():
        logger.error(f"Results file not found: {results_file}")
        return

    df = pd.read_csv(results_file)
    logger.info(f"Loaded {len(df)} results from {results_file}")

    # Generate and save report
    report = generate_report(df, output_path)
    report_file = output_path / "analysis_report.txt"
    with open(report_file, "w") as f:
        f.write(report)

    logger.info(f"Report saved to: {report_file}")
    print("\n" + report)

    # Save JSON
    json_file = output_path / "analysis.json"
    with open(json_file, "w") as f:
        json.dump({
            "overall": calculate_overall_score(df),
            "results": df.to_dict("records"),
        }, f, indent=2)
    logger.info(f"JSON saved to: {json_file}")


if __name__ == "__main__":
    main()
