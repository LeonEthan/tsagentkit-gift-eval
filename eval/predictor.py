"""TSAgentKit predictor for GIFT-Eval."""

from typing import Any
import numpy as np
import pandas as pd
import tqdm
from gluonts.dataset import Dataset as GluonTSDataset
from gluonts.dataset.util import forecast_start
from gluonts.model import Forecast
from gluonts.model.forecast import QuantileForecast
from gluonts.model.predictor import RepresentablePredictor
from gluonts.transform.feature import LastValueImputation

from tsagentkit import run_forecast, TaskSpec


QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class TSAgentKitPredictor(RepresentablePredictor):
    """GluonTS-compatible predictor wrapping TSAgentKit."""

    def __init__(
        self,
        h: int | None = None,
        freq: str | None = None,
        quantiles: list[float] | None = None,
        max_length: int | None = None,
        batch_size: int = 512,
        mode: str = "standard",
    ):
        super().__init__(prediction_length=h, freq=freq)
        self.h = h
        self.freq = freq
        self.quantiles = quantiles or QUANTILES
        self.max_length = max_length
        self.imputation = LastValueImputation()
        self.batch_size = batch_size
        self.mode = mode
        self.alias = f"TSAgentKit-{mode}"

    def _to_df(self, dataset: GluonTSDataset) -> tuple[pd.DataFrame, dict]:
        """Convert GluonTS dataset to DataFrame for TSAgentKit."""
        dfs = []
        metadata = {}

        for entry in dataset:
            target = np.asarray(entry["target"], dtype=np.float32)

            if self.max_length and len(target) > self.max_length:
                entry["start"] += len(target) - self.max_length
                target = target[-self.max_length:]

            if np.isnan(target).any():
                target = self.imputation(target)

            if target.ndim > 1:
                raise ValueError("Only univariate time series supported")

            fcst_start = forecast_start(entry)
            uid = f"{entry['item_id']}-{fcst_start}"

            ds = pd.date_range(
                start=entry["start"].to_timestamp(),
                freq=entry["start"].freq,
                periods=len(target),
            )

            dfs.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": target}))
            metadata[uid] = {"item_id": entry["item_id"], "fcst_start": fcst_start}

        df = pd.concat(dfs, ignore_index=True).sort_values(["unique_id", "ds"])
        return df.reset_index(drop=True), metadata

    def _predict_batch(
        self, batch: list, h: int, freq: str
    ) -> list[Forecast]:
        """Predict a batch using TSAgentKit."""
        df, metadata = self._to_df(batch)

        task_spec = TaskSpec(h=h, freq=freq, tsfm_policy={"mode": "preferred"})
        result = run_forecast(data=df, task_spec=task_spec, mode=self.mode)
        fcst_df = result.forecast.df

        forecasts = []
        for uid, meta in metadata.items():
            fcst_uid = fcst_df[fcst_df["unique_id"] == uid]

            if len(fcst_uid) == 0:
                forecast_arrays = np.zeros((h, len(self.quantiles) + 1))
            else:
                mean_values = fcst_uid["yhat"].values
                arrays = [mean_values]

                for q in self.quantiles:
                    q_col = f"q{q}"
                    arrays.append(fcst_uid[q_col].values if q_col in fcst_uid.columns else mean_values)

                forecast_arrays = np.column_stack(arrays)

            forecasts.append(QuantileForecast(
                forecast_arrays=forecast_arrays.T,
                forecast_keys=["mean"] + [f"{q}" for q in self.quantiles],
                item_id=meta["item_id"],
                start_date=meta["fcst_start"],
            ))

        return forecasts

    def predict(self, dataset: GluonTSDataset, **kwargs: Any) -> list[Forecast]:
        """Generate forecasts for the dataset."""
        forecasts = []
        batch = []

        h = self.h
        if hasattr(dataset, "test_data") and hasattr(dataset.test_data, "prediction_length"):
            h = dataset.test_data.prediction_length
        elif hasattr(dataset, "prediction_length"):
            h = dataset.prediction_length

        if h is None:
            raise ValueError("horizon `h` must be provided")

        for entry in tqdm.tqdm(dataset, total=len(dataset)):
            self.freq = entry.get("freq", self.freq)
            batch.append(entry)

            if len(batch) == self.batch_size:
                forecasts.extend(self._predict_batch(batch, h, self.freq))
                batch = []

        if batch:
            forecasts.extend(self._predict_batch(batch, h, self.freq))

        return forecasts
