import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import model
from model import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    ModelNotFoundError,
    _calculate_30d_return,
    _engineer_features,
    _prepare_history,
    _recommend_entry_signal,
    load_trained_model,
    train_and_forecast,
    train_freight_model,
)


class RecommendEntrySignalTests(unittest.TestCase):
    def test_low_route_risk_keeps_spot_signal_for_falling_rates(self):
        signal, score = _recommend_entry_signal(
            -7.64, 0.0, 0.0, 0.30, "LOW"
        )

        self.assertEqual(
            signal, "FAVOR SPOT EXPOSURE — Softening Outlook & Low Risk"
        )
        self.assertEqual(score, -1)

    def test_rising_cargo_moves_falling_bdi_outlook_toward_hedging(self):
        signal, score = _recommend_entry_signal(
            -7.64, 3.0, 0.0, 0.30, "LOW"
        )

        self.assertEqual(
            signal, "PARTIAL HEDGE (50/50) — Mixed BDI vs. Commodity Trend"
        )
        self.assertEqual(score, 0)

    def test_rising_bunker_moves_falling_bdi_outlook_toward_hedging(self):
        signal, score = _recommend_entry_signal(
            -7.64, 0.0, 5.0, 0.30, "LOW"
        )

        self.assertEqual(
            signal, "PARTIAL HEDGE (50/50) — Mixed BDI vs. Rising Fuel Costs"
        )
        self.assertEqual(score, 0)

    def test_high_congestion_recommends_lock_in_even_with_falling_bdi(self):
        signal, score = _recommend_entry_signal(
            -7.64, 0.0, 0.0, 0.50, "LOW"
        )

        self.assertEqual(
            signal, "LOCK IN / HEDGE — High Port Congestion Risk"
        )
        self.assertEqual(score, 1)

    def test_high_weather_risk_recommends_lock_in(self):
        signal, _ = _recommend_entry_signal(-7.64, 0.0, 0.0, 0.30, "HIGH")

        self.assertEqual(signal, "LOCK IN / HEDGE — High Weather Risk")

    def test_combined_high_weather_and_congestion_gets_combined_headline(self):
        signal, score = _recommend_entry_signal(-7.64, 0.0, 0.0, 0.50, "HIGH")

        self.assertEqual(signal, "LOCK IN / HEDGE — High Port & Weather Risk")
        self.assertEqual(score, 1)

    def test_rising_cargo_and_bunker_can_outweigh_falling_bdi(self):
        signal, score = _recommend_entry_signal(-7.64, 3.0, 5.0, 0.30, "LOW")

        self.assertEqual(signal, "LOCK IN / HEDGE — Rising Cargo & Fuel Costs")
        self.assertEqual(score, 1)

    def test_material_rate_increase_recommends_lock_in(self):
        signal, _ = _recommend_entry_signal(4.0, 0.0, 0.0, 0.30, "LOW")

        self.assertEqual(signal, "LOCK IN / HEDGE — Firm BDI Outlook")

    def test_calculates_return_over_30_observation_steps(self):
        values = pd.Series([100.0] * 30 + [103.0])

        self.assertAlmostEqual(_calculate_30d_return(values), 3.0)


class StationarizedFeatureTests(unittest.TestCase):
    def setUp(self):
        rows = 70
        index = np.arange(rows, dtype=float)
        self.data = pd.DataFrame(
            {
                "Date": pd.date_range("2025-01-01", periods=rows),
                "Freight_Rate": 100.0 + index,
                "Congestion_Index": 0.1 + index / 1000.0,
                "Demand_Index": 80.0 + index,
                "Bunker_Price": 50.0 + index / 2.0,
                "USD_INR": 80.0 + index / 10.0,
                "Copper_Price": 3.0 + index / 100.0,
                "Cargo_Commodity": 200.0 + index / 5.0,
            }
        )

    def test_ratio_and_macro_features_use_only_prior_observations(self):
        history = _prepare_history(self.data)
        features = _engineer_features(history)
        latest = features.iloc[-1]
        rates = history["Freight_Rate"]

        self.assertAlmostEqual(latest["ret_1"], rates.iloc[-2] / rates.iloc[-3] - 1)
        self.assertAlmostEqual(latest["ret_7"], rates.iloc[-2] / rates.iloc[-9] - 1)
        self.assertAlmostEqual(
            latest["sma_7_ratio"],
            rates.iloc[-2] / rates.iloc[-8:-1].mean() - 1.0,
        )
        self.assertAlmostEqual(
            latest["vol_14"],
            rates.pct_change(fill_method=None).rolling(14).std().iloc[-2],
        )
        self.assertAlmostEqual(
            latest["bunker_ret_1"],
            history["Bunker_Price"].iloc[-2]
            / history["Bunker_Price"].iloc[-3]
            - 1.0,
        )
        self.assertAlmostEqual(
            latest["congestion_idx"], history["Congestion_Index"].iloc[-2]
        )

    def test_changing_current_row_does_not_change_current_features(self):
        history = _prepare_history(self.data)
        features = _engineer_features(history)
        changed_data = self.data.copy()
        for column in (
            "Freight_Rate",
            "Congestion_Index",
            "Bunker_Price",
            "USD_INR",
            "Copper_Price",
            "Cargo_Commodity",
        ):
            changed_data.loc[changed_data.index[-1], column] *= 1.5
        changed_features = _engineer_features(_prepare_history(changed_data))

        np.testing.assert_allclose(
            features.loc[features.index[-1], FEATURES].to_numpy(dtype=float),
            changed_features.loc[
                changed_features.index[-1], FEATURES
            ].to_numpy(dtype=float),
        )


class PersistedModelTests(unittest.TestCase):
    def setUp(self):
        rows = 200
        index = np.arange(rows, dtype=float)
        self.data = pd.DataFrame(
            {
                "Date": pd.date_range("2025-01-01", periods=rows),
                "Freight_Rate": 100.0 + index + 4.0 * np.sin(index / 9.0),
                "Congestion_Index": 0.25 + 0.05 * np.sin(index / 13.0),
                "Demand_Index": 80.0 + index / 10.0,
                "Bunker_Price": 70.0 + index / 20.0,
                "USD_INR": 84.0 + index / 100.0,
                "Copper_Price": 4.0 + index / 500.0,
                "Cargo_Commodity": 200.0 + index / 3.0,
                "origin": "Test origin",
                "destination": "Paradip",
                "vessel_type": "Panamax",
                "cargo": "Thermal / Coking Coal",
            }
        )
        load_trained_model.clear()

    def tearDown(self):
        load_trained_model.clear()

    def test_inference_uses_persisted_bundle_without_refitting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(
                model, "MODEL_PATH", Path(temp_dir) / "global_freight_model.joblib"
            ), patch.object(
                model,
                "_new_model_pipeline",
                side_effect=self._small_pipeline,
            ):
                bundle = train_freight_model(self.data)
                self.assertEqual(bundle["last_data_date"], "2025-07-19")
                with patch.object(
                    model,
                    "_new_model_pipeline",
                    side_effect=AssertionError("inference attempted to fit the model"),
                ):
                    result = train_and_forecast(
                        self.data,
                        horizon_days=7,
                        origin="Unseen origin",
                        destination="Paradip",
                        vessel="Panamax",
                        cargo="Thermal / Coking Coal",
                    )

        self.assertEqual(len(result["forecast_df"]), 7)
        self.assertEqual(
            result["metrics"]["Model"].tolist(),
            ["Global Freight Model", "Naive Persistence Baseline"],
        )
        self.assertEqual(bundle["features"], model.FEATURE_COLS)
        self.assertEqual(
            bundle["model"].named_steps["preprocessor"].transformers[0][2],
            CATEGORICAL_FEATURES,
        )

    def test_missing_model_raises_instead_of_retraining(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(
                model, "MODEL_PATH", Path(temp_dir) / "global_freight_model.joblib"
            ), patch.object(
                model,
                "train_freight_model",
                side_effect=AssertionError("missing model triggered training"),
            ):
                with self.assertRaisesRegex(
                    ModelNotFoundError, "Pre-trained global model not found"
                ):
                    load_trained_model()

    @staticmethod
    def _small_pipeline():
        preprocessor = ColumnTransformer(
            [
                (
                    "categorical",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                    CATEGORICAL_FEATURES,
                ),
                ("numeric", "passthrough", NUMERIC_FEATURES),
            ]
        )
        return Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", DummyRegressor(strategy="mean")),
            ]
        )


if __name__ == "__main__":
    unittest.main()
