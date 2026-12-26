"""Direct multi-horizon freight-rate forecasting and chronological evaluation."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from data_loader import CARGO_TYPES


FEATURES = [
    "ret_1",
    "ret_7",
    "ret_14",
    "ret_30",
    "sma_7_ratio",
    "sma_30_ratio",
    "vol_14",
    "bunker_ret_1",
    "usd_inr_ret_1",
    "copper_ret_1",
    "cargo_commodity_ret_1",
    "congestion_idx",
    "day_sin",
    "day_cos",
]
FEATURE_COLUMNS = FEATURES
MODEL_NAMES = ("XGBoost", "LightGBM", "Ridge")
REQUIRED_COLUMNS = ("Date", "Freight_Rate", "Congestion_Index", "Demand_Index")
MACRO_DEFAULTS = {
    "Bunker_Price": 75.0,
    "USD_INR": 84.0,
    "Copper_Price": 4.2,
}


def _new_models() -> Dict[str, Any]:
    """Create fresh, reproducible estimators for a fit or validation fold."""
    return {
        "XGBoost": XGBRegressor(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=80,
            learning_rate=0.04,
            max_depth=-1,
            num_leaves=15,
            min_child_samples=5,
            verbosity=-1,
            random_state=42,
            n_jobs=-1,
        ),
        "Ridge": Ridge(alpha=10.0),
    }


def _prepare_history(data: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            f"Input data is missing required columns: {', '.join(missing)}"
        )

    history = data.copy()
    history["Date"] = pd.to_datetime(history["Date"], errors="coerce")
    for column in ("Freight_Rate", "Congestion_Index", "Demand_Index"):
        history[column] = pd.to_numeric(history[column], errors="coerce")

    for column, fallback in MACRO_DEFAULTS.items():
        if column not in history.columns:
            history[column] = fallback
        history[column] = pd.to_numeric(history[column], errors="coerce").fillna(
            fallback
        )
    if "Cargo_Commodity" not in history.columns:
        history["Cargo_Commodity"] = history["Bunker_Price"]
    history["Cargo_Commodity"] = (
        pd.to_numeric(history["Cargo_Commodity"], errors="coerce")
        .fillna(history["Bunker_Price"])
    )

    history = (
        history.dropna(subset=REQUIRED_COLUMNS)
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    if history.empty:
        raise ValueError("Input data contains no valid daily observations")
    if (history["Freight_Rate"] <= 0).any():
        raise ValueError("Freight_Rate values must be positive")
    if not np.isfinite(history["Freight_Rate"]).all():
        raise ValueError("Freight_Rate values must be finite")
    return history


def _engineer_features(history: pd.DataFrame) -> pd.DataFrame:
    ordered = history.sort_values("Date").copy()
    rate = ordered["Freight_Rate"]
    previous_rate = rate.shift(1)

    features = pd.DataFrame(index=ordered.index)
    for period in (1, 7, 14, 30):
        features[f"ret_{period}"] = rate.pct_change(
            periods=period, fill_method=None
        ).shift(1)
    for window in (7, 30):
        features[f"sma_{window}_ratio"] = (
            previous_rate
            .div(rate.rolling(window=window, min_periods=window).mean().shift(1))
            .sub(1.0)
        )
    features["vol_14"] = (
        rate.pct_change(periods=1, fill_method=None)
        .rolling(window=14, min_periods=14)
        .std()
        .shift(1)
    )

    for column, feature in (
        ("Bunker_Price", "bunker_ret_1"),
        ("USD_INR", "usd_inr_ret_1"),
        ("Copper_Price", "copper_ret_1"),
        ("Cargo_Commodity", "cargo_commodity_ret_1"),
    ):
        features[feature] = ordered[column].pct_change(
            periods=1, fill_method=None
        ).shift(1)
    features["congestion_idx"] = ordered["Congestion_Index"].shift(1)

    day_of_year = ordered["Date"].dt.dayofyear
    features["day_sin"] = np.sin(
        2.0 * np.pi * day_of_year / 365.25
    ).shift(1)
    features["day_cos"] = np.cos(
        2.0 * np.pi * day_of_year / 365.25
    ).shift(1)
    features["Freight_Rate"] = rate
    features["Date"] = ordered["Date"]
    return (
        features.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=FEATURES)
        .reset_index(drop=True)
    )


def _mean_absolute_percentage_error(
    actual: np.ndarray, predicted: np.ndarray
) -> float:
    nonzero = actual != 0
    if not np.any(nonzero):
        return float("nan")
    return float(
        np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]))
        * 100.0
    )


def _ensemble_predictions(
    estimators: Dict[str, Any], features: pd.DataFrame
) -> np.ndarray:
    return np.mean(
        np.vstack([estimator.predict(features) for estimator in estimators.values()]),
        axis=0,
    )


def _recommend_entry_signal(
    pct_change: float,
    cargo_30d_ret: float,
    bunker_30d_ret: float,
    congestion_idx: float,
    weather_risk: str,
) -> tuple[str, int]:
    """Score BDI at -1/0/+1; rising cargo/fuel add one and port risk adds two."""
    weather = weather_risk.upper()
    if weather not in {"LOW", "MODERATE", "HIGH"}:
        raise ValueError(f"Unknown weather risk: {weather_risk}")

    bdi_score = 1 if pct_change >= 3.0 else -1 if pct_change <= -3.0 else 0
    rising_cargo = cargo_30d_ret >= 3.0
    rising_bunker = bunker_30d_ret >= 5.0
    elevated_port_weather_risk = weather == "HIGH" or congestion_idx >= 0.50
    uplift_score = (
        int(rising_cargo)
        + int(rising_bunker)
        + 2 * int(elevated_port_weather_risk)
    )
    composite_score = bdi_score + uplift_score

    if elevated_port_weather_risk:
        if weather == "HIGH" and congestion_idx >= 0.50:
            entry_signal = "LOCK IN / HEDGE — High Port & Weather Risk"
        elif weather == "HIGH":
            entry_signal = "LOCK IN / HEDGE — High Weather Risk"
        else:
            entry_signal = "LOCK IN / HEDGE — High Port Congestion Risk"
    elif composite_score >= 1:
        if bdi_score > 0:
            entry_signal = "LOCK IN / HEDGE — Firm BDI Outlook"
        elif rising_cargo and rising_bunker:
            entry_signal = "LOCK IN / HEDGE — Rising Cargo & Fuel Costs"
        else:
            entry_signal = "LOCK IN / HEDGE — Rising Cargo or Fuel Costs"
    elif composite_score <= -1:
        entry_signal = "FAVOR SPOT EXPOSURE — Softening Outlook & Low Risk"
    elif bdi_score < 0:
        if rising_cargo and rising_bunker:
            entry_signal = (
                "PARTIAL HEDGE (50/50) — Mixed BDI vs. Cargo / Fuel Trends"
            )
        elif rising_cargo:
            entry_signal = (
                "PARTIAL HEDGE (50/50) — Mixed BDI vs. Commodity Trend"
            )
        else:
            entry_signal = (
                "PARTIAL HEDGE (50/50) — Mixed BDI vs. Rising Fuel Costs"
            )
    else:
        entry_signal = "PARTIAL HEDGE (50/50) — BDI Outlook Near Neutral"

    return entry_signal, composite_score


def _calculate_30d_return(series: pd.Series) -> float:
    """Calculate the 30-observation percentage change, or zero without a baseline."""
    if len(series) <= 30:
        return 0.0

    previous = float(series.iloc[-31])
    current = float(series.iloc[-1])
    if previous == 0.0:
        return 0.0

    result = (current / previous - 1.0) * 100.0
    return float(result) if np.isfinite(result) else 0.0


@st.cache_data(ttl=3600, show_spinner=False)
def train_and_forecast(
    data: pd.DataFrame,
    horizon_days: int = 30,
    cargo: str = "Thermal / Coking Coal",
    preferred_vessel: Optional[str] = None,
    *,
    origin: str,
    destination: str,
    vessel: str,
    weather_risk: str = "LOW",
    congestion_idx: Optional[float] = None,
    demurrage_exposure_pct: float = 0.0,
) -> Dict[str, Any]:
    """Train direct horizon models, evaluate chronologically, and project a rate path."""
    if horizon_days not in (7, 30, 60, 90):
        raise ValueError("horizon_days must be 7, 30, 60, or 90")
    if cargo not in CARGO_TYPES:
        raise ValueError(f"Unknown cargo type: {cargo}")
    if not origin or not destination or not vessel:
        raise ValueError("origin, destination, and vessel are required")
    if preferred_vessel is not None and preferred_vessel != vessel:
        raise ValueError("vessel and preferred_vessel must match")

    history = _prepare_history(data)
    feature_data = _engineer_features(history)
    target_data = history.loc[:, ["Date", "Freight_Rate"]].copy()
    target_data["Target_Date"] = target_data["Date"].shift(-horizon_days)
    target_data["Target_Rate"] = target_data["Freight_Rate"].shift(-horizon_days)
    target_data["Target_Delta"] = (
        target_data["Target_Rate"] - target_data["Freight_Rate"]
    )
    supervised = (
        feature_data.merge(
            target_data.loc[
                :, ["Date", "Target_Date", "Target_Rate", "Target_Delta"]
            ],
            on="Date",
            how="inner",
            validate="one_to_one",
        )
        .dropna(subset=["Target_Date", "Target_Rate", "Target_Delta"])
        .sort_values("Date")
        .reset_index(drop=True)
    )

    if len(supervised) < 12:
        raise ValueError(
            "Not enough observations for the selected direct forecast horizon; "
            "provide more daily history."
        )
    split_at = int(len(supervised) * 0.85)
    if split_at <= 0 or split_at >= len(supervised):
        raise ValueError("Not enough observations for an 85/15 chronological split")
    target_cutoff = supervised.loc[split_at, "Target_Date"]
    training = supervised.loc[supervised["Target_Date"] < target_cutoff].reset_index(
        drop=True
    )
    holdout = supervised.loc[supervised["Target_Date"] >= target_cutoff].reset_index(
        drop=True
    )
    if training.empty or holdout.empty:
        raise ValueError("Not enough observations for an 85/15 chronological split")

    splitter = TimeSeriesSplit(n_splits=3)
    fold_actuals: List[np.ndarray] = []
    fold_predictions: Dict[str, List[np.ndarray]] = {
        name: [] for name in MODEL_NAMES
    }
    fold_baselines: List[np.ndarray] = []
    try:
        folds = list(splitter.split(training))
    except ValueError as error:
        raise ValueError(
            "Not enough training observations for 3-fold walk-forward validation"
        ) from error

    for train_indices, validation_indices in folds:
        validation = training.iloc[validation_indices]
        first_validation_date = validation["Date"].iloc[0]
        fold_training = training.iloc[train_indices]
        fold_training = fold_training.loc[
            fold_training["Target_Date"] < first_validation_date
        ]
        if fold_training.empty:
            raise ValueError(
                "Not enough history for 3-fold validation after purging "
                "overlapping forecast-horizon targets"
            )

        x_fold_train = fold_training.loc[:, FEATURES]
        y_fold_train = fold_training["Target_Delta"].to_numpy(dtype=float)
        x_validation = validation.loc[:, FEATURES]
        validation_current_rates = validation["Freight_Rate"].to_numpy(dtype=float)
        fold_actuals.append(validation["Target_Rate"].to_numpy(dtype=float))
        fold_baselines.append(validation["Freight_Rate"].to_numpy(dtype=float))
        for name, estimator in _new_models().items():
            estimator.fit(x_fold_train, y_fold_train)
            fold_predictions[name].append(
                validation_current_rates + estimator.predict(x_validation)
            )

    actual_walk_forward = np.concatenate(fold_actuals)
    walk_forward_mae = {
        name: mean_absolute_error(
            actual_walk_forward, np.concatenate(fold_predictions[name])
        )
        for name in MODEL_NAMES
    }
    ensemble_walk_forward = np.mean(
        np.vstack(
            [
                np.concatenate(fold_predictions[name])
                for name in MODEL_NAMES
            ]
        ),
        axis=0,
    )
    walk_forward_mae["Ensemble (Avg 3)"] = mean_absolute_error(
        actual_walk_forward, ensemble_walk_forward
    )
    walk_forward_mae["Naive Persistence Baseline"] = mean_absolute_error(
        actual_walk_forward, np.concatenate(fold_baselines)
    )

    x_train = training.loc[:, FEATURES]
    y_train = training["Target_Delta"].to_numpy(dtype=float)
    x_holdout = holdout.loc[:, FEATURES]
    y_holdout = holdout["Target_Rate"].to_numpy(dtype=float)
    holdout_current_rates = holdout["Freight_Rate"].to_numpy(dtype=float)
    holdout_predictions: Dict[str, np.ndarray] = {}
    for name, estimator in _new_models().items():
        estimator.fit(x_train, y_train)
        holdout_predictions[name] = (
            holdout_current_rates + estimator.predict(x_holdout)
        )
    holdout_predictions["Ensemble (Avg 3)"] = np.mean(
        np.vstack([holdout_predictions[name] for name in MODEL_NAMES]),
        axis=0,
    )
    holdout_predictions["Naive Persistence Baseline"] = holdout[
        "Freight_Rate"
    ].to_numpy(dtype=float)

    model_order = [
        *MODEL_NAMES,
        "Ensemble (Avg 3)",
        "Naive Persistence Baseline",
    ]
    holdout_mae = {
        name: mean_absolute_error(y_holdout, holdout_predictions[name])
        for name in model_order
    }
    holdout_mape = {
        name: _mean_absolute_percentage_error(y_holdout, holdout_predictions[name])
        for name in model_order
    }
    metrics = pd.DataFrame(
        {
            "Model": model_order,
            "Walk-Forward MAE ($/MT)": [
                walk_forward_mae[name] for name in model_order
            ],
            "Holdout MAE ($/MT)": [holdout_mae[name] for name in model_order],
            "Holdout MAPE (%)": [holdout_mape[name] for name in model_order],
            "Accuracy (%)": [
                round(100.0 - holdout_mape[name], 2) for name in model_order
            ],
        }
    )

    final_training = supervised
    final_models = _new_models()
    x_final = final_training.loc[:, FEATURES]
    y_final = final_training["Target_Delta"].to_numpy(dtype=float)
    for estimator in final_models.values():
        estimator.fit(x_final, y_final)

    latest_features = feature_data.loc[:, FEATURES].tail(1)
    current_rate = float(history["Freight_Rate"].iloc[-1])
    forecast_model = "Ridge"
    forecast_target_delta = float(
        final_models[forecast_model].predict(latest_features)[0]
    )
    forecast_target_rate = current_rate + forecast_target_delta
    forecast_mae = float(holdout_mae[forecast_model])
    forecast_dates = pd.date_range(
        start=history["Date"].iloc[-1] + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )
    forecast_rates = current_rate + (
        forecast_target_rate - current_rate
    ) * np.arange(1, horizon_days + 1, dtype=float) / horizon_days
    forecast_df = pd.DataFrame(
        {
            "Date": forecast_dates,
            "Forecast_Rate": forecast_rates,
            "Lower_Bound": np.maximum(0.0, forecast_rates - forecast_mae),
            "Upper_Bound": forecast_rates + forecast_mae,
        }
    )
    avg_future_rate = float(forecast_df["Forecast_Rate"].mean())
    pct_change = (avg_future_rate / current_rate - 1.0) * 100.0

    cargo_30d_ret = _calculate_30d_return(history["Cargo_Commodity"])
    bunker_30d_ret = _calculate_30d_return(history["Bunker_Price"])
    if congestion_idx is None:
        congestion_idx = float(history["Congestion_Index"].iloc[-1])
    if not np.isfinite(congestion_idx):
        raise ValueError("congestion_idx must be finite")

    bdi_base_score = (
        1 if pct_change >= 3.0 else -1 if pct_change <= -3.0 else 0
    )
    entry_signal, composite_score = _recommend_entry_signal(
        pct_change,
        cargo_30d_ret,
        bunker_30d_ret,
        congestion_idx,
        weather_risk,
    )
    uplift_reasons = []
    rising_cargo = cargo_30d_ret >= 3.0
    rising_bunker = bunker_30d_ret >= 5.0
    elevated_port_weather_risk = (
        weather_risk.upper() == "HIGH" or congestion_idx >= 0.50
    )
    if rising_cargo:
        uplift_reasons.append("cargo commodity is up at least 3% over 30 observations")
    if rising_bunker:
        uplift_reasons.append("bunker prices are up at least 5% over 30 observations")
    if elevated_port_weather_risk:
        uplift_reasons.append("port/weather risk is elevated")
    uplift_score = (
        int(rising_cargo)
        + int(rising_bunker)
        + 2 * int(elevated_port_weather_risk)
    )
    uplift_text = (
        "; ".join(uplift_reasons)
        if uplift_reasons
        else "no cargo, bunker, or port/weather uplift is active"
    )
    entry_reason = (
        f"The interpolated {horizon_days}-day outlook averages "
        f"${avg_future_rate:,.2f}/MT, {pct_change:+.2f}% versus the current "
        f"${current_rate:,.2f}/MT. Cargo commodity 30-observation change: "
        f"{cargo_30d_ret:+.2f}%; bunker 30-observation change: "
        f"{bunker_30d_ret:+.2f}%; destination congestion: "
        f"{congestion_idx:.0%}; {weather_risk.upper()} Open-Meteo weather risk. "
        f"Recommendation uplift: {uplift_text}. Composite score "
        f"{composite_score:+d} (BDI base {bdi_base_score:+d}, "
        f"uplift {uplift_score:+d}). Estimated demurrage exposure "
        f"is {demurrage_exposure_pct:.1f}% of reference freight cost."
    )

    recent_rates = history["Freight_Rate"].tail(30)
    volatility_pct = (
        float(recent_rates.std(ddof=1) / recent_rates.mean() * 100.0)
        if len(recent_rates) > 1 and recent_rates.mean() != 0
        else 0.0
    )
    if volatility_pct >= 10.0:
        risk_level = "HIGH"
    elif volatility_pct >= 5.0:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    return {
        "metrics": metrics,
        "forecast_df": forecast_df,
        "current_rate": current_rate,
        "forecast_target_rate": forecast_target_rate,
        "avg_future_rate": avg_future_rate,
        "pct_change": float(pct_change),
        "forecast_model": forecast_model,
        "forecast_target_delta": forecast_target_delta,
        "forecast_mae": forecast_mae,
        "baseline_mae": float(holdout_mae["Naive Persistence Baseline"]),
        "beats_baseline": bool(
            holdout_mae[forecast_model]
            < holdout_mae["Naive Persistence Baseline"]
        ),
        "entry_signal": entry_signal,
        "entry_reason": entry_reason,
        "cargo_30d_ret": cargo_30d_ret,
        "bunker_30d_ret": bunker_30d_ret,
        "congestion_idx": float(congestion_idx),
        "composite_score": composite_score,
        "risk_level": risk_level,
        "volatility_pct": volatility_pct,
        "origin": origin,
        "destination": destination,
        "vessel": vessel,
        "cargo": cargo,
        "preferred_vessel": preferred_vessel,
    }


train_forecast = train_and_forecast
