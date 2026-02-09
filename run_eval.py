#!/usr/bin/env python3
"""
Run TSAgentKit evaluation on GIFT-Eval benchmark.

Usage:
    python run_eval.py --dataset m4_hourly --term short
    python run_eval.py --all --mode standard
    python run_eval.py --download --storage-path ./data
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from eval import GIFTEvalRunner, SHORT_DATASETS, MED_LONG_DATASETS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("eval.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def get_all_configs():
    """Get all dataset configurations."""
    configs = [(ds, "short") for ds in SHORT_DATASETS]
    for ds in MED_LONG_DATASETS:
        configs.extend([(ds, "medium"), (ds, "long")])
    return configs


def load_progress(progress_file):
    """Load progress from file."""
    if Path(progress_file).exists():
        with open(progress_file) as f:
            return json.load(f)
    return {"completed": [], "failed": []}


def save_progress(progress, progress_file):
    """Save progress to file."""
    with open(progress_file, "w") as f:
        json.dump(progress, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Run TSAgentKit on GIFT-Eval")
    parser.add_argument("--dataset", type=str, help="Single dataset to evaluate")
    parser.add_argument("--datasets", type=str, nargs="+", help="Multiple datasets")
    parser.add_argument("--term", type=str, default="short", choices=["short", "medium", "long"])
    parser.add_argument("--all", action="store_true", help="Run on all datasets")
    parser.add_argument("--mode", type=str, default="standard", choices=["quick", "standard", "strict"])
    parser.add_argument("--storage-path", type=str, default="./gift_eval_data")
    parser.add_argument("--output-path", type=str, default="./results")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--download", action="store_true", help="Download dataset")
    parser.add_argument("--resume", action="store_true", help="Resume from previous run")
    parser.add_argument("--max-datasets", type=int, help="Limit number of datasets (for testing)")

    args = parser.parse_args()

    storage_path = Path(args.storage_path).resolve()
    output_path = Path(args.output_path).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    os.environ["GIFT_EVAL"] = str(storage_path)

    # Download data
    if args.download:
        GIFTEvalRunner.download_data(storage_path)
        logger.info("Download complete.")
        return

    if not storage_path.exists():
        logger.error(f"Data not found at {storage_path}. Run with --download first.")
        sys.exit(1)

    # Determine datasets to run
    if args.all:
        datasets_to_run = get_all_configs()
    elif args.datasets:
        datasets_to_run = [(ds, args.term) for ds in args.datasets]
    elif args.dataset:
        datasets_to_run = [(args.dataset, args.term)]
    else:
        logger.error("Must specify --dataset, --datasets, or --all")
        sys.exit(1)

    if args.max_datasets:
        datasets_to_run = datasets_to_run[: args.max_datasets]

    # Load progress
    progress_file = output_path / "progress.json"
    if args.resume:
        progress = load_progress(progress_file)
        completed = set(tuple(x) for x in progress["completed"])
        failed = set(tuple(x) for x in progress["failed"])
        datasets_to_run = [x for x in datasets_to_run if tuple(x) not in completed]
        logger.info(f"Resuming: {len(datasets_to_run)} remaining, {len(completed)} completed")
    else:
        progress = {"completed": [], "failed": []}
        completed, failed = set(), set()

    logger.info(f"Running TSAgentKit ({args.mode} mode) on {len(datasets_to_run)} dataset(s)")

    # Run evaluation
    start_time = datetime.now()

    for i, (dataset_name, term) in enumerate(datasets_to_run, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{len(datasets_to_run)}] {dataset_name}/{term}")
        logger.info(f"{'='*60}")

        try:
            runner = GIFTEvalRunner(
                dataset_name=dataset_name,
                term=term,
                output_path=output_path,
                storage_path=storage_path,
                mode=args.mode,
            )
            results = runner.evaluate(batch_size=args.batch_size)

            mase = results["eval_metrics/MASE[0.5]"].iloc[0]
            smape = results["eval_metrics/sMAPE[0.5]"].iloc[0]
            crps = results["eval_metrics/mean_weighted_sum_quantile_loss"].iloc[0]

            logger.info(f"MASE: {mase:.4f}, sMAPE: {smape:.4f}, CRPS: {crps:.4f}")

            completed.add((dataset_name, term))
            progress["completed"].append([dataset_name, term])
            failed.discard((dataset_name, term))

        except Exception as e:
            logger.error(f"Failed: {e}")
            failed.add((dataset_name, term))
            progress["failed"].append([dataset_name, term, str(e)])

        save_progress(progress, progress_file)

        # Calculate ETA
        elapsed = (datetime.now() - start_time).total_seconds()
        avg_time = elapsed / i
        remaining = len(datasets_to_run) - i
        eta = datetime.now() + __import__("pandas").Timedelta(seconds=avg_time * remaining)
        logger.info(f"Progress: {i}/{len(datasets_to_run)} - ETA: {eta.strftime('%Y-%m-%d %H:%M:%S')}")

    # Summary
    logger.info(f"\n{'='*60}")
    logger.info("EVALUATION COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"Completed: {len(completed)}/{len(datasets_to_run) + len(completed)}")

    if failed:
        logger.warning(f"Failed: {len(failed)}")
        for item in progress["failed"][-len(failed):]:
            logger.warning(f"  - {item[0]}/{item[1]}")


if __name__ == "__main__":
    main()
