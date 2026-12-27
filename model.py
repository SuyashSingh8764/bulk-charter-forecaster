"""Direct multi-horizon freight-rate forecasting and chronological evaluation."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from data_loader import (
    CARGO_TYPES,
    INDIA_PORTS,
    ORIGIN_PORTS,
    VESSEL_TYPES,
    load_bdi_data,
)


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
CATEGORICAL_FEATURES = ["origin", "destination", "vessel_type", "cargo"]
NUMERIC_FEATURES = [*FEATURES, "horizon_days"]
FEATURE_COLS = [*CATEGORICAL_FEATURES, *NUMERIC_FEATURES]
FEATURE_COLUMNS = FEATURE_COLS
FORECAST_MODEL_NAME = "Global Freight Model"
MODEL_METRIC_NAMES = (FORECAST_MODEL_NAME, "Naive Persistence Baseline")
REQUIRED_COLUMNS = ("Date", "Freight_Rate", "Congestion_Index", "Demand_Index")
MACRO_DEFAULTS = {
    "Bunker_Price": 75.0,
    "USD_INR": 84.0,
    "Copper_Price": 4.2,
}
MODEL_DIRECTORY = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIRECTORY / "global_freight_model.joblib"
FORECAST_HORIZONS = (7, 30, 60, 90)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the saved global freight model is missing."""


def configured_series_specs() -> List[Dict[str, str]]:
    """Return each configured freight series once for global-model training."""
    return [
        {
            "origin": origin,
            "destination": destination,
            "vessel_type": vessel,
            "cargo": cargo,
        }
        for origin in ORIGIN_PORTS
        for destination in INDIA_PORTS
        for vessel in VESSEL_TYPES
        for cargo in CARGO_TYPES
    ]


def _new_model_pipeline() -> Pipeline:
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
            (
                "regressor",
                LGBMRegressor(
                    n_estimators=80,
                    learning_rate=0.04,
                    max_depth=-1,
                    num_leaves=15,
                    min_child_samples=5,
                    verbosity=-1,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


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


def build_global_training_data(
    csv_path: Optional[str] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, str]], None]] = None,
) -> pd.DataFrame:
    """Load every configured route/vessel/cargo series for one global model."""
    data_path = csv_path or str(Path(__file__).resolve().with_name("freightdata.csv"))
    specs = configured_series_specs()
    histories = []
    for index, spec in enumerate(specs, start=1):
        history, _ = load_bdi_data(
            spec["origin"],
            spec["destination"],
            spec["vessel_type"],
            cargo=spec["cargo"],
            csv_path=data_path,
            horizon_days=30,
        )
        for column, value in spec.items():
            history[column] = value
        histories.append(history)
        if progress_callback is not None:
            progress_callback(index, len(specs), spec)

    combined = pd.concat(histories, ignore_index=True)
    for column in CATEGORICAL_FEATURES:
        combined[column] = combined[column].astype("category")
    return combined


def _prepare_global_supervised_data(histories: pd.DataFrame) -> pd.DataFrame:
    missing = [
        column
        for column in CATEGORICAL_FEATURES
        if column not in histories.columns
    ]
    if missing:
        raise ValueError(
            "Global training data is missing categorical columns: "
            + ", ".join(missing)
        )

    samples = []
    for category_values, series in histories.groupby(
        CATEGORICAL_FEATURES, sort=False, observed=True
    ):
        history = _prepare_history(series)
        features = _engineer_features(history)
        targets = history.loc[:, ["Date", "Freight_Rate"]].copy()
        for horizon_days in FORECAST_HORIZONS:
            horizon_targets = targets.loc[:, ["Date", "Freight_Rate"]].copy()
            horizon_targets["Target_Date"] = horizon_targets["Date"].shift(
                -horizon_days
            )
            horizon_targets["Target_Rate"] = horizon_targets["Freight_Rate"].shift(
                -horizon_days
            )
            horizon_targets["Target_Delta"] = (
                horizon_targets["Target_Rate"] - horizon_targets["Freight_Rate"]
            )
            supervised = (
                features.merge(
                    horizon_targets.loc[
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
            if supervised.empty:
                continue
            for column, value in zip(CATEGORICAL_FEATURES, category_values):
                supervised[column] = value
            supervised["horizon_days"] = horizon_days
            samples.append(supervised)

    if not samples:
        raise ValueError("Global training data contains no valid forecast targets")
    combined = pd.concat(samples, ignore_index=True)
    combined["horizon_days"] = combined["horizon_days"].astype("int16")
    for column in CATEGORICAL_FEATURES:
        combined[column] = combined[column].astype("category")
    return combined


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


def train_freight_model(data: pd.DataFrame) -> Dict[str, Any]:
    """Validate, fit, and persist the single global freight model."""
    supervised = _prepare_global_supervised_data(data)
    target_dates = np.sort(supervised["Target_Date"].unique())
    if len(target_dates) < 12:
        raise ValueError("Not enough unique target dates for global model training")
    split_at = int(len(target_dates) * 0.85)
    if split_at <= 0 or split_at >= len(target_dates):
        raise ValueError("Not enough observations for an 85/15 chronological split")
    cutoff_date = target_dates[split_at]
    training = supervised.loc[supervised["Target_Date"] < cutoff_date]
    holdout = supervised.loc[supervised["Target_Date"] >= cutoff_date]
    if training.empty or holdout.empty:
        raise ValueError("Not enough observations for an 85/15 chronological split")

    training_dates = target_dates[:split_at]
    if len(training_dates) < 4:
        raise ValueError("Not enough dates for 3-fold walk-forward validation")
    fold_actuals: List[np.ndarray] = []
    fold_predictions: List[np.ndarray] = []
    fold_baselines: List[np.ndarray] = []
    splitter = TimeSeriesSplit(n_splits=3)
    for training_indices, validation_indices in splitter.split(training_dates):
        fold_cutoff = training_dates[training_indices[-1]]
        validation_dates = training_dates[validation_indices]
        fold_training = supervised.loc[
            supervised["Target_Date"] <= fold_cutoff
        ]
        validation = supervised.loc[
            supervised["Target_Date"].isin(validation_dates)
        ]
        estimator = _new_model_pipeline()
        estimator.fit(
            fold_training.loc[:, FEATURE_COLS],
            fold_training["Target_Delta"].to_numpy(dtype=float),
        )
        predictions = (
            validation["Freight_Rate"].to_numpy(dtype=float)
            + estimator.predict(validation.loc[:, FEATURE_COLS])
        )
        fold_actuals.append(validation["Target_Rate"].to_numpy(dtype=float))
        fold_predictions.append(predictions)
        fold_baselines.append(validation["Freight_Rate"].to_numpy(dtype=float))

    walk_forward_actual = np.concatenate(fold_actuals)
    walk_forward_prediction = np.concatenate(fold_predictions)
    walk_forward_baseline = np.concatenate(fold_baselines)

    validation_model = _new_model_pipeline()
    validation_model.fit(
        training.loc[:, FEATURE_COLS],
        training["Target_Delta"].to_numpy(dtype=float),
    )
    holdout_prediction = (
        holdout["Freight_Rate"].to_numpy(dtype=float)
        + validation_model.predict(holdout.loc[:, FEATURE_COLS])
    )
    holdout_actual = holdout["Target_Rate"].to_numpy(dtype=float)
    holdout_baseline = holdout["Freight_Rate"].to_numpy(dtype=float)
    walk_forward_mae = {
        FORECAST_MODEL_NAME: mean_absolute_error(
            walk_forward_actual, walk_forward_prediction
        ),
        "Naive Persistence Baseline": mean_absolute_error(
            walk_forward_actual, walk_forward_baseline
        ),
    }
    holdout_mae = {
        FORECAST_MODEL_NAME: mean_absolute_error(holdout_actual, holdout_prediction),
        "Naive Persistence Baseline": mean_absolute_error(
            holdout_actual, holdout_baseline
        ),
    }
    holdout_mape = {
        FORECAST_MODEL_NAME: _mean_absolute_percentage_error(
            holdout_actual, holdout_prediction
        ),
        "Naive Persistence Baseline": _mean_absolute_percentage_error(
            holdout_actual, holdout_baseline
        ),
    }
    metrics = pd.DataFrame(
        {
            "Model": list(MODEL_METRIC_NAMES),
            "Walk-Forward MAE ($/MT)": [
                walk_forward_mae[name] for name in MODEL_METRIC_NAMES
            ],
            "Holdout MAE ($/MT)": [
                holdout_mae[name] for name in MODEL_METRIC_NAMES
            ],
            "Holdout MAPE (%)": [
                holdout_mape[name] for name in MODEL_METRIC_NAMES
            ],
            "Accuracy (%)": [
                round(100.0 - holdout_mape[name], 2)
                for name in MODEL_METRIC_NAMES
            ],
        }
    )

    trained_model = _new_model_pipeline()
    trained_model.fit(
        supervised.loc[:, FEATURE_COLS],
        supervised["Target_Delta"].to_numpy(dtype=float),
    )
    bundle = {
        "model": trained_model,
        "features": FEATURE_COLS,
        "metrics": metrics.to_dict(orient="list"),
        "trained_at": str(pd.Timestamp.now().date()),
        "last_data_date": str(pd.to_datetime(data["Date"]).max().date()),
    }
    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle


@st.cache_resource(show_spinner=False)
def load_trained_model(
    _training_data: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Load the global model; rebuild it if an existing pickle cannot be decoded."""
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError as error:
        raise ModelNotFoundError(
            "Pre-trained global model not found. Click 'Update / Retrain Model' "
            "in Model Maintenance."
        ) from error
    except (TypeError, ValueError, KeyError, AttributeError):
        st.warning(
            "The saved global model could not be loaded with this environment; "
            "retraining it for compatibility."
        )
        training_data = (
            _training_data
            if _training_data is not None
            else build_global_training_data()
        )
        return train_freight_model(training_data)


def metrics_frame(bundle: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(bundle["metrics"])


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
    """Load a pre-trained model and project a rate path from latest features."""
    if horizon_days not in FORECAST_HORIZONS:
        raise ValueError("horizon_days must be 7, 30, 60, or 90")
    if cargo not in CARGO_TYPES:
        raise ValueError(f"Unknown cargo type: {cargo}")
    if not origin or not destination or not vessel:
        raise ValueError("origin, destination, and vessel are required")

    if preferred_vessel is not None and preferred_vessel != vessel:
        raise ValueError("vessel and preferred_vessel must match")

    history = _prepare_history(data)
    feature_data = _engineer_features(history)
    bundle = load_trained_model()
    metrics = metrics_frame(bundle)
    holdout_mae = dict(
        zip(metrics["Model"], metrics["Holdout MAE ($/MT)"].astype(float))
    )
    latest_features = feature_data.loc[:, FEATURES].tail(1).copy()
    latest_features["origin"] = origin
    latest_features["destination"] = destination
    latest_features["vessel_type"] = vessel
    latest_features["cargo"] = cargo
    latest_features["horizon_days"] = horizon_days
    latest_features = latest_features.loc[:, bundle["features"]]
    current_rate = float(history["Freight_Rate"].iloc[-1])
    forecast_model = FORECAST_MODEL_NAME
    forecast_target_delta = float(
        bundle["model"].predict(latest_features)[0]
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
