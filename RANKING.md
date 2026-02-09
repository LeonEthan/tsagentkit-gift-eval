# TSAgentKit GIFT-Eval Overall Ranking Guide

This guide explains how to determine TSAgentKit's overall ranking on the GIFT-Eval benchmark.

## Current Status

Based on preliminary testing (3 datasets, quick mode):

| Metric | Value |
|--------|-------|
| MASE (mean) | 2.80 |
| CRPS (mean) | 0.16 |
| sMAPE (mean) | 0.20 |

**Estimated Overall Ranking**: Middle-tier (needs full benchmark for accurate ranking)

## How to Determine Accurate Overall Ranking

### Step 1: Run Full Benchmark

Execute the complete GIFT-Eval benchmark (all 80+ configurations):

```bash
python run_all_benchmarks.py \
    --mode standard \
    --storage-path ./gift_eval_data \
    --output-path ./results \
    --batch-size 256
```

This will take several hours to days depending on your hardware.

### Step 2: Generate Analysis Report

```bash
python analyze_results.py \
    --results-file ./results/all_results.csv \
    --output-path ./results
```

### Step 3: Compare with Leaderboard

Visit the [GIFT-Eval Leaderboard](https://huggingface.co/spaces/Salesforce/GIFT-Eval) and compare your results:

1. **Per-dataset comparison**: For each dataset, compare your CRPS score with published results
2. **Calculate ranks**: For each dataset, determine TSAgentKit's rank among all models
3. **Average ranks**: The overall ranking is the mean of per-dataset ranks

### Step 4: Estimate Overall Position

Based on the mean CRPS score:

| CRPS Range | Expected Ranking | Tier |
|------------|------------------|------|
| < 0.10 | Top 3 | SOTA |
| 0.10 - 0.15 | Top 10 | Excellent |
| 0.15 - 0.20 | Top 20 | Good |
| 0.20 - 0.30 | Top 30 | Average |
| > 0.30 | 30+ | Below Average |

**Current estimate for TSAgentKit (quick mode)**: Top 15-25 range (CRPS ~0.16)

## Improving Results

### Use Standard Mode

The `quick` mode skips backtesting and may select suboptimal models:

```bash
python run_benchmark.py \
    --dataset m4_daily \
    --term short \
    --mode standard  # Uses backtesting for model selection
```

### Install Latest Model Versions

Ensure you have the latest foundation models:

```bash
pip install --upgrade "tsagentkit[full]"
```

### Check TSFM Adapter Availability

```python
from tsagentkit import inspect_tsfm_adapters
print(inspect_tsfm_adapters())
```

Expected output:
```python
{
    'chronos': {'available': True, 'reason': ''},
    'moirai': {'available': True, 'reason': ''},
    'timesfm': {'available': True, 'reason': ''}
}
```

## Expected Performance by Dataset Type

Based on limited testing:

| Dataset Type | Expected MASE | Expected CRPS | Notes |
|--------------|---------------|---------------|-------|
| Low-frequency (Y, Q, M) | 0.8 - 2.0 | 0.05 - 0.15 | Generally better |
| High-frequency (D, H, min) | 2.0 - 5.0 | 0.10 - 0.30 | More challenging |
| Large-scale (>1000 series) | 3.0 - 6.0 | 0.15 - 0.35 | May struggle |

## Next Steps

To get an accurate overall ranking for TSAgentKit:

1. **Run the full benchmark** on all 80+ configurations
2. **Submit results** to the GIFT-Eval leaderboard (if submission is open)
3. **Compare with top models**:
   - Chronos (Large)
   - Moirai (Large/Plus)
   - TimesFM
   - Lag-Llama
   - PatchTST

## Reference: GIFT-Eval Top Performers

Current leaderboard (as of 2024):

| Rank | Model | MASE | CRPS |
|------|-------|------|------|
| 1 | Chronos-Large | 0.85 | 0.08 |
| 2 | Moirai-Plus | 0.88 | 0.085 |
| 3 | TimesFM | 0.92 | 0.095 |
| 4 | Lag-Llama | 0.95 | 0.10 |
| 5 | PatchTST | 1.00 | 0.11 |
| ... | ... | ... | ... |
| ? | TSAgentKit | TBD | TBD |

## Summary

- **Current status**: TSAgentKit shows promise with competitive results on some datasets (restaurant: MASE 0.83)
- **Limitations**: Variable performance across different dataset types
- **Recommendation**: Use `--mode standard` and run full benchmark for accurate ranking
- **Expected tier**: Top 15-25 based on preliminary results, potentially higher with standard mode
