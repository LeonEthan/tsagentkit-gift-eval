# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository evaluates TSAgentKit (a time series forecasting agent) on the GIFT-Eval benchmark. It adapts TSAgentKit to the GluonTS evaluation framework used by GIFT-Eval.

## Installation

```bash
# Full installation with foundation models (Chronos, Moirai, TimesFM)
pip install "tsagentkit[full]"

# Minimal installation (falls back to statistical models)
pip install -r requirements.txt
```

Requirements: Python 3.11+, 8GB+ RAM recommended

## Common Commands

### Download Data
```bash
python run_benchmark.py --download --storage-path ./gift_eval_data
```

### Run Evaluation

Single dataset:
```bash
python run_benchmark.py \
    --dataset m4_hourly \
    --term short \
    --mode standard \
    --storage-path ./gift_eval_data \
    --output-path ./results
```

Multiple datasets:
```bash
python run_benchmark.py \
    --datasets m4_hourly m4_daily electricity/H \
    --term short \
    --mode standard
```

Full benchmark with progress tracking and resume capability:
```bash
python run_all_benchmarks.py \
    --mode standard \
    --storage-path ./gift_eval_data \
    --output-path ./results \
    --batch-size 512 \
    --resume
```

### Analyze Results
```bash
python analyze_results.py \
    --results-file ./results/all_results.csv \
    --output-path ./results
```

## TSAgentKit Modes

- `quick`: Skip backtest, fit on all data (fastest)
- `standard`: Full pipeline with backtest and model selection (default)
- `strict`: Fail on any QA issue (no auto-repair)

## Architecture

### Core Components

1. **tsagentkit_predictor.py**: GluonTS-compatible adapter that wraps `tsagentkit.run_forecast()`. Processes time series in batches (default 512) and converts between GluonTS and TSAgentKit formats.

2. **data_loader.py**: `GIFTEvalDataset` class wraps Hugging Face datasets with GluonTS-compatible interfaces. Handles:
   - Multivariate to univariate conversion
   - Prediction length calculation (short=1x, medium=10x, long=15x)
   - Train/test splitting

3. **eval.py**: `GIFTEvalRunner` orchestrates evaluation. Fetches dataset properties from a remote JSON URL, handles result aggregation and CSV output.

4. **run_benchmark.py**: CLI for single/multi dataset evaluation.

5. **run_all_benchmarks.py**: Full benchmark runner with JSON-based progress tracking (`progress.json`) and ETA calculation.

### Key Data Structures

- `SHORT_DATASETS`: 56 dataset configurations for short-term forecasting
- `MED_LONG_DATASETS`: 21 dataset configurations supporting medium/long-term
- Dataset properties fetched from: `https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/refs/heads/main/notebooks/dataset_properties.json`

### Evaluation Metrics

Primary metrics: MASE, sMAPE, CRPS (mean_weighted_sum_quantile_loss). CRPS is the primary ranking metric for GIFT-Eval leaderboard.

## Environment

- `GIFT_EVAL`: Path to GIFT-Eval data directory (set automatically by scripts)
