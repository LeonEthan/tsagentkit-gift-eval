"""GIFT-Eval evaluation runner."""

import logging
from pathlib import Path

import pandas as pd
import requests
from gluonts.ev.metrics import (
    MSE, MAE, MASE, MAPE, SMAPE, MSIS, RMSE, NRMSE, ND, MeanWeightedSumQuantileLoss
)
from gluonts.model import evaluate_model
from gluonts.time_feature import get_seasonality
from huggingface_hub import snapshot_download

from .data_loader import GIFTEvalDataset
from .predictor import TSAgentKitPredictor, QUANTILES

logger = logging.getLogger(__name__)

METRICS = [
    MSE(forecast_type="mean"),
    MSE(forecast_type=0.5),
    MAE(),
    MASE(),
    MAPE(),
    SMAPE(),
    MSIS(),
    RMSE(),
    NRMSE(),
    ND(),
    MeanWeightedSumQuantileLoss(quantile_levels=QUANTILES),
]

DATASET_PROPERTIES_URL = (
    "https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/"
    "refs/heads/main/notebooks/dataset_properties.json"
)

PRETTY_NAMES = {
    "saugeenday": "saugeen",
    "temperature_rain_with_missing": "temperature_rain",
    "kdd_cup_2018_with_missing": "kdd_cup_2018",
    "car_parts_with_missing": "car_parts",
}


class GIFTEvalRunner:
    """Evaluation runner for GIFT-Eval benchmark."""

    @staticmethod
    def download_data(storage_path: Path | str) -> None:
        """Download GIFT-Eval dataset from Hugging Face."""
        logger.info(f"Downloading GIFT-Eval dataset to {storage_path}...")
        snapshot_download(
            repo_id="Salesforce/GiftEval",
            repo_type="dataset",
            local_dir=storage_path,
        )
        logger.info("Download complete!")

    def __init__(
        self,
        dataset_name: str,
        term: str,
        output_path: Path | str | None = None,
        storage_path: Path | str | None = None,
        mode: str = "standard",
    ):
        # Load dataset properties
        response = requests.get(DATASET_PROPERTIES_URL, timeout=30)
        response.raise_for_status()
        self.dataset_properties = response.json()

        # Parse dataset name
        if "/" in dataset_name:
            ds_key, ds_freq = dataset_name.split("/")
            ds_key = ds_key.lower()
        else:
            ds_key = dataset_name.lower()
            ds_freq = self.dataset_properties[ds_key]["frequency"]

        ds_key = PRETTY_NAMES.get(ds_key, ds_key)
        self.ds_config = f"{ds_key}/{ds_freq}/{term}"
        self.ds_key = ds_key
        self.mode = mode

        # Initialize dataset
        temp_ds = GIFTEvalDataset(
            name=dataset_name, term=term, to_univariate=False, storage_path=storage_path
        )
        to_univariate = temp_ds.target_dim != 1

        self.dataset = GIFTEvalDataset(
            name=dataset_name, term=term, to_univariate=to_univariate, storage_path=storage_path
        )
        self.dataset_name = dataset_name
        self.seasonality = get_seasonality(self.dataset.freq)
        self.output_path = Path(output_path) if output_path else None

    def evaluate(
        self,
        predictor: TSAgentKitPredictor | None = None,
        batch_size: int = 512,
        overwrite: bool = False,
    ) -> pd.DataFrame:
        """Evaluate TSAgentKit on the loaded dataset."""
        if predictor is None:
            predictor = TSAgentKitPredictor(mode=self.mode, batch_size=batch_size)

        logger.info(f"Evaluating {self.dataset_name} with TSAgentKit ({self.mode} mode)...")

        res = evaluate_model(
            predictor,
            test_data=self.dataset.test_data,
            metrics=METRICS,
            axis=None,
            mask_invalid_label=True,
            allow_nan_forecast=False,
            seasonality=self.seasonality,
        )

        model_name = f"TSAgentKit-{self.mode}"
        results_data = [
            [
                self.ds_config,
                model_name,
                res["MSE[mean]"].iloc[0],
                res["MSE[0.5]"].iloc[0],
                res["MAE[0.5]"].iloc[0],
                res["MASE[0.5]"].iloc[0],
                res["MAPE[0.5]"].iloc[0],
                res["sMAPE[0.5]"].iloc[0],
                res["MSIS"].iloc[0],
                res["RMSE[mean]"].iloc[0],
                res["NRMSE[mean]"].iloc[0],
                res["ND[0.5]"].iloc[0],
                res["mean_weighted_sum_quantile_loss"].iloc[0],
                self.dataset_properties[self.ds_key]["domain"],
                self.dataset_properties[self.ds_key]["num_variates"],
            ]
        ]

        columns = [
            "dataset", "model",
            "eval_metrics/MSE[mean]", "eval_metrics/MSE[0.5]", "eval_metrics/MAE[0.5]",
            "eval_metrics/MASE[0.5]", "eval_metrics/MAPE[0.5]", "eval_metrics/sMAPE[0.5]",
            "eval_metrics/MSIS", "eval_metrics/RMSE[mean]", "eval_metrics/NRMSE[mean]",
            "eval_metrics/ND[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss",
            "domain", "num_variates",
        ]

        results_df = pd.DataFrame(results_data, columns=columns)

        if self.output_path:
            csv_file = self.output_path / "all_results.csv"
            csv_file.parent.mkdir(parents=True, exist_ok=True)

            if csv_file.exists() and not overwrite:
                results_df = pd.concat([pd.read_csv(csv_file), results_df])

            results_df.to_csv(csv_file, index=False)
            logger.info(f"Results saved to {csv_file}")

        return results_df
