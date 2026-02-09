# TSAgentKit GIFT-Eval Evaluation

Evaluation scripts for running TSAgentKit on the [GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval) benchmark.

## Installation

This project uses [uv](https://docs.astral.sh/uv/) for environment management.

### Using UV (Recommended)

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone <repo-url>
cd tsagentkit-gift-eval

# Create virtual environment and install dependencies
uv sync                    # Basic installation
uv sync --extra full       # With foundation models (Chronos, Moirai, TimesFM)

# Run commands with uv
uv run python run_eval.py --dataset m4_hourly --term short
```

### Using pip

```bash
# With foundation models (Chronos, Moirai, TimesFM)
pip install "tsagentkit[full]"

# Or minimal installation
pip install tsagentkit gluonts datasets pandas numpy
```

## Quick Start

### 1. Download Data

```bash
python run_eval.py --download --storage-path ./gift_eval_data
```

### 2. Run Evaluation

Single dataset:
```bash
python run_eval.py --dataset m4_hourly --term short --mode standard
```

Multiple datasets:
```bash
python run_eval.py --datasets m4_hourly m4_daily electricity/H --term short
```

Full benchmark with resume capability:
```bash
python run_eval.py --all --mode standard --resume --batch-size 512
```

### 3. Analyze Results

```bash
python analyze.py --results-file ./results/all_results.csv
```

## Modes

- `quick`: Skip backtest, fit on all data (fastest)
- `standard`: Full pipeline with backtest and model selection (default)
- `strict`: Fail on any QA issue

## Programmatic Usage

```python
from eval import GIFTEvalRunner, TSAgentKitPredictor

# Download data
GIFTEvalRunner.download_data("./gift_eval_data")

# Run evaluation
runner = GIFTEvalRunner(
    dataset_name="m4_hourly",
    term="short",
    output_path="./results",
    storage_path="./gift_eval_data",
    mode="standard",
)
results = runner.evaluate(batch_size=512)

print(f"MASE: {results['eval_metrics/MASE[0.5]'].iloc[0]}")
print(f"CRPS: {results['eval_metrics/mean_weighted_sum_quantile_loss'].iloc[0]}")
```

## Directory Structure

```
.
├── eval/                      # Core evaluation package
│   ├── __init__.py
│   ├── predictor.py           # TSAgentKit GluonTS predictor
│   ├── data_loader.py         # GIFT-Eval dataset loader
│   └── runner.py              # Evaluation runner
├── run_eval.py                # Main evaluation script
├── analyze.py                 # Results analysis script
└── gift_eval_data/            # Dataset storage
```

## Metrics

Primary metrics (GIFT-Eval standard):
- **MASE**: Mean Absolute Scaled Error
- **sMAPE**: Symmetric Mean Absolute Percentage Error
- **CRPS**: Continuous Ranked Probability Score

CRPS is the primary ranking metric for the GIFT-Eval leaderboard.

## Datasets

- **Short-term**: 56 dataset configurations (1x prediction length)
- **Medium/Long-term**: 21 dataset configurations (10x/15x prediction length)

See `eval/data_loader.py` for the full dataset list.

## Development

```bash
# Run linting
uv run ruff check .
uv run ruff format .

# Run tests
uv run pytest

# Activate shell in venv
source .venv/bin/activate
# or on Windows:
.venv\Scripts\activate
```
