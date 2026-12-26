import unittest

import numpy as np
import pandas as pd

from model import (
    FEATURES,
    _calculate_30d_return,
    _engineer_features,
    _prepare_history,
    _recommend_entry_signal,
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


if __name__ == "__main__":
    unittest.main()
