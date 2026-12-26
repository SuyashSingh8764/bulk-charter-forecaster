"""Data sources and route parameters for the bulk charter forecaster."""

from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import requests
import streamlit as st


INDIA_PORTS = {
    "Paradip": {
        "max_loa": 300.0,
        "max_beam": 46.0,
        "max_draft": 16.5,
        "handling_rate_tpd": 45000.0,
        "congestion_base": 0.35,
        "lat": 20.26,
        "lon": 86.67,
    },
    "Vizag": {
        "max_loa": 300.0,
        "max_beam": 50.0,
        "max_draft": 18.1,
        "handling_rate_tpd": 50000.0,
        "congestion_base": 0.30,
        "lat": 17.69,
        "lon": 83.29,
    },
    "Gangavaram": {
        "max_loa": 325.0,
        "max_beam": 50.0,
        "max_draft": 20.0,
        "handling_rate_tpd": 60000.0,
        "congestion_base": 0.25,
        "lat": 17.62,
        "lon": 83.24,
    },
    "Gopalpur": {
        "max_loa": 290.0,
        "max_beam": 45.0,
        "max_draft": 18.5,
        "handling_rate_tpd": 35000.0,
        "congestion_base": 0.30,
        "lat": 19.30,
        "lon": 84.97,
    },
    "Dhamra": {
        "max_loa": 300.0,
        "max_beam": 50.0,
        "max_draft": 18.0,
        "handling_rate_tpd": 55000.0,
        "congestion_base": 0.22,
        "lat": 20.80,
        "lon": 86.97,
    },
    "Sagar-Sandheads": {
        "max_loa": 290.0,
        "max_beam": 45.0,
        "max_draft": 14.5,
        "handling_rate_tpd": 22000.0,
        "congestion_base": 0.45,
        "lat": 21.65,
        "lon": 88.07,
    },
    "Haldia": {
        "max_loa": 190.0,
        "max_beam": 32.0,
        "max_draft": 8.5,
        "handling_rate_tpd": 15000.0,
        "congestion_base": 0.55,
        "lat": 22.03,
        "lon": 88.06,
    },
}

ORIGIN_PORTS = {
    "Australia (Newcastle)": {
        "distance_nm": 5300.0,
        "max_draft": 17.5,
        "base_rate_usd_mt": 18.5,
    },
    "Indonesia (Samarinda)": {
        "distance_nm": 2800.0,
        "max_draft": 13.0,
        "base_rate_usd_mt": 11.0,
    },
    "Mozambique (Maputo)": {
        "distance_nm": 4100.0,
        "max_draft": 14.2,
        "base_rate_usd_mt": 15.5,
    },
    "Russia (Vostochny)": {
        "distance_nm": 5600.0,
        "max_draft": 16.0,
        "base_rate_usd_mt": 21.0,
    },
    "USA (Norfolk)": {
        "distance_nm": 10200.0,
        "max_draft": 16.5,
        "base_rate_usd_mt": 31.0,
    },
}

VESSEL_TYPES = {
    "Handysize": {
        "min_dwt": 15000.0,
        "max_dwt": 40000.0,
        "loa": 180.0,
        "beam": 28.0,
        "draft": 10.5,
        "speed_kn": 12.0,
        "rate_mult": 1.15,
        "daily_charter_usd": 12000.0,
    },
    "Supramax": {
        "min_dwt": 40000.0,
        "max_dwt": 65000.0,
        "loa": 200.0,
        "beam": 32.0,
        "draft": 12.5,
        "speed_kn": 12.5,
        "rate_mult": 1.0,
        "daily_charter_usd": 16000.0,
    },
    "Panamax": {
        "min_dwt": 65000.0,
        "max_dwt": 85000.0,
        "loa": 230.0,
        "beam": 32.0,
        "draft": 14.5,
        "speed_kn": 13.0,
        "rate_mult": 0.9,
        "daily_charter_usd": 20000.0,
    },
    "Capesize": {
        "min_dwt": 100000.0,
        "max_dwt": 200000.0,
        "loa": 290.0,
        "beam": 45.0,
        "draft": 18.0,
        "speed_kn": 14.0,
        "rate_mult": 0.8,
        "daily_charter_usd": 30000.0,
    },
}

CARGO_TYPES = {
    "Thermal / Coking Coal": {
        "preferred_vessels": ["Capesize", "Panamax", "Supramax"],
        "stowage_m3_mt": 1.30,
        "handling_mult": 1.00,
        "rate_mult": 1.00,
        "ticker": "BZ=F",
    },
    "Iron Ore": {
        "preferred_vessels": ["Capesize", "Panamax"],
        "stowage_m3_mt": 0.45,
        "handling_mult": 1.15,
        "rate_mult": 0.96,
        "ticker": "SLX",
    },
    "Grain (Wheat)": {
        "preferred_vessels": ["Panamax", "Supramax", "Handysize"],
        "stowage_m3_mt": 1.32,
        "handling_mult": 0.72,
        "rate_mult": 1.12,
        "ticker": "ZW=F",
    },
    "Soybeans / Agri-Bulk": {
        "preferred_vessels": ["Panamax", "Supramax"],
        "stowage_m3_mt": 1.38,
        "handling_mult": 0.70,
        "rate_mult": 1.14,
        "ticker": "ZS=F",
    },
    "Bauxite / Alumina": {
        "preferred_vessels": ["Capesize", "Panamax", "Supramax"],
        "stowage_m3_mt": 0.95,
        "handling_mult": 0.95,
        "rate_mult": 1.02,
        "ticker": "ALI=F",
    },
    "Cement / Clinker": {
        "preferred_vessels": ["Supramax", "Handysize"],
        "stowage_m3_mt": 0.75,
        "handling_mult": 0.78,
        "rate_mult": 1.10,
        "ticker": "HG=F",
    },
    "Fertilizer (Urea / Potash)": {
        "preferred_vessels": ["Supramax", "Handysize"],
        "stowage_m3_mt": 1.20,
        "handling_mult": 0.65,
        "rate_mult": 1.18,
        "ticker": "NTR",
    },
    "Limestone / Dolomite": {
        "preferred_vessels": ["Panamax", "Supramax", "Handysize"],
        "stowage_m3_mt": 0.78,
        "handling_mult": 1.05,
        "rate_mult": 0.98,
        "ticker": "HG=F",
    },
}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_port_weather(destination: str) -> Dict[str, Any]:
    """Fetch current wave and wind conditions, using baseline delay offline."""
    port = INDIA_PORTS[destination]
    fallback = {
        "wave_height_m": None,
        "wind_speed_kmh": None,
        "weather_risk": "LOW",
        "delay_multiplier": 1.0,
        "status": "Unavailable (baseline delay used)",
    }

    try:
        marine_response = requests.get(
            "https://marine-api.open-meteo.com/v1/marine",
            params={
                "latitude": port["lat"],
                "longitude": port["lon"],
                "current": "wave_height",
            },
            timeout=5,
        )
        marine_response.raise_for_status()
        weather_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": port["lat"],
                "longitude": port["lon"],
                "current": "wind_speed_10m",
                "wind_speed_unit": "kmh",
            },
            timeout=5,
        )
        weather_response.raise_for_status()
        wave_height = float(marine_response.json()["current"]["wave_height"])
        wind_speed = float(weather_response.json()["current"]["wind_speed_10m"])
        if (
            not np.isfinite(wave_height)
            or wave_height < 0
            or not np.isfinite(wind_speed)
            or wind_speed < 0
        ):
            raise ValueError("Open-Meteo returned invalid current conditions")

        if wave_height >= 2.5 or wind_speed >= 45.0:
            weather_risk, delay_multiplier = "HIGH", 1.6
        elif wave_height >= 1.5 or wind_speed >= 30.0:
            weather_risk, delay_multiplier = "MODERATE", 1.25
        else:
            weather_risk, delay_multiplier = "LOW", 1.0

        return {
            "wave_height_m": wave_height,
            "wind_speed_kmh": wind_speed,
            "weather_risk": weather_risk,
            "delay_multiplier": delay_multiplier,
            "status": "Live (Open-Meteo)",
        }
    except (
        requests.RequestException,
        KeyError,
        TypeError,
        ValueError,
    ):
        return fallback


def _extract_close(prices: pd.DataFrame, ticker: str) -> Optional[pd.Series]:
    """Extract one ticker's Close series across yfinance column layouts."""
    if prices.empty:
        return None

    if isinstance(prices.columns, pd.MultiIndex):
        for level in range(prices.columns.nlevels):
            if "Close" not in prices.columns.get_level_values(level):
                continue
            close = prices.xs("Close", axis=1, level=level)
            if isinstance(close, pd.Series):
                return close
            if ticker in close.columns:
                return close[ticker]
            if close.shape[1] == 1:
                return close.iloc[:, 0]
        return None

    if "Close" in prices.columns:
        close = prices["Close"]
        if isinstance(close, pd.DataFrame):
            if ticker in close.columns:
                return close[ticker]
            if close.shape[1] == 1:
                return close.iloc[:, 0]
        return close
    if ticker in prices.columns:
        close = prices[ticker]
        if isinstance(close, pd.DataFrame):
            return close.iloc[:, 0] if close.shape[1] == 1 else None
        return close
    return None


def _naive_timestamp(value: Union[str, date, datetime]) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert(None)
    return timestamp.normalize()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_macro_proxies(
    start_date: Union[str, date, datetime],
    end_date: Union[str, date, datetime],
    cargo: str = "Thermal / Coking Coal",
) -> pd.DataFrame:
    """Fetch daily commodity/macro closes, filling unavailable proxies safely."""
    cargo_data = CARGO_TYPES[cargo]
    start = _naive_timestamp(start_date)
    end = _naive_timestamp(end_date)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    dates = pd.date_range(start=start, end=end, freq="D")
    fallback_values = {
        "Bunker_Price": 75.0,
        "USD_INR": 84.0,
        "Copper_Price": 4.2,
    }
    result = pd.DataFrame({"Date": dates})
    for column, value in fallback_values.items():
        result[column] = value
    result["Cargo_Commodity"] = result["Bunker_Price"]
    result.attrs["live_tickers"] = []
    result.attrs["macro_status"] = "Fallback values (yfinance unavailable)"

    try:
        import yfinance as yf

        cargo_ticker = cargo_data["ticker"]
        prices = yf.download(
            ["BZ=F", "INR=X", "HG=F", cargo_ticker],
            start=start,
            end=end + pd.Timedelta(days=1),
            progress=False,
            auto_adjust=False,
        )
        if prices.empty:
            return result

        price_dates = pd.DatetimeIndex(
            pd.to_datetime(prices.index, errors="coerce", utc=True)
            .tz_convert(None)
            .normalize()
        )
        available: Dict[str, pd.Series] = {}
        column_tickers = {
            "Bunker_Price": "BZ=F",
            "USD_INR": "INR=X",
            "Copper_Price": "HG=F",
            "Cargo_Commodity": cargo_ticker,
        }
        for column, ticker in column_tickers.items():
            close = _extract_close(prices, ticker)
            if close is None:
                continue
            series = pd.Series(
                pd.to_numeric(close.to_numpy(), errors="coerce"),
                index=price_dates,
                name=column,
            )
            series = series.loc[~series.index.duplicated(keep="last")]
            available[column] = series

        if available:
            downloaded = pd.concat(available.values(), axis=1).sort_index()
            downloaded = downloaded.reindex(dates)
            live_tickers = [
                ticker
                for column, ticker in column_tickers.items()
                if column in downloaded
                and downloaded[column].notna().any()
            ]
            for column, fallback in fallback_values.items():
                if column not in downloaded:
                    downloaded[column] = fallback
                else:
                    downloaded[column] = downloaded[column].ffill().bfill().fillna(
                        fallback
                    )
            if "Cargo_Commodity" not in downloaded:
                downloaded["Cargo_Commodity"] = downloaded["Bunker_Price"]
            else:
                downloaded["Cargo_Commodity"] = (
                    downloaded["Cargo_Commodity"]
                    .ffill()
                    .bfill()
                    .fillna(downloaded["Bunker_Price"])
                )
            result = downloaded.reset_index(names="Date")
            result.attrs["live_tickers"] = sorted(set(live_tickers))
            if live_tickers:
                result.attrs["macro_status"] = (
                    "Live yfinance proxies (fallbacks applied where unavailable)"
                )
        return result
    except Exception:
        return result


def fetch_brent_proxy(
    start_date: Union[str, date, datetime],
    end_date: Union[str, date, datetime],
) -> pd.DataFrame:
    """Fetch live Brent closes, retaining the earlier helper's empty fallback."""
    proxies = fetch_macro_proxies(start_date, end_date)
    if "BZ=F" not in proxies.attrs.get("live_tickers", []):
        return pd.DataFrame(columns=["Date", "Bunker_Price"])
    return proxies.loc[:, ["Date", "Bunker_Price"]].copy()


def generate_fallback_history(
    start_date: Optional[Union[str, date, datetime]] = None,
    end_date: Optional[Union[str, date, datetime]] = None,
) -> pd.DataFrame:
    """Create a deterministic, explicitly synthetic daily BDI history."""
    end = pd.Timestamp(end_date or pd.Timestamp.today()).normalize()
    start = pd.Timestamp(start_date).normalize() if start_date else end - pd.Timedelta(days=5 * 365)
    if start > end:
        raise ValueError("start_date must be on or before end_date")

    dates = pd.date_range(start=start, end=end, freq="D")
    elapsed_days = (dates - dates[0]).days.to_numpy()
    trend = 0.12 * elapsed_days
    seasonal = 450.0 * np.sin(2.0 * np.pi * elapsed_days / 365.25)
    bdi = np.maximum(500.0, 1800.0 + trend + seasonal)
    return pd.DataFrame({"Date": dates, "BDI": bdi})


@st.cache_data(ttl=3600, show_spinner=False)
def load_bdi_data(
    origin: str,
    destination: str,
    vessel: str,
    cargo: str = "Thermal / Coking Coal",
    csv_path: str = "freightdata.csv",
    horizon_days: int = 30,
) -> Tuple[pd.DataFrame, str]:
    """Load BDI observations and derive route-level forecasting features."""
    if horizon_days not in (7, 30, 60, 90):
        raise ValueError("horizon_days must be 7, 30, 60, or 90")

    origin_data = ORIGIN_PORTS[origin]
    destination_data = INDIA_PORTS[destination]
    vessel_data = VESSEL_TYPES[vessel]
    cargo_data = CARGO_TYPES[cargo]

    csv_file = Path(csv_path)
    if not csv_file.is_absolute():
        csv_file = Path(__file__).resolve().parent / csv_file
    try:
        raw_data = pd.read_csv(csv_file)
        source_label = "Local CSV"
    except FileNotFoundError:
        raw_data = generate_fallback_history()
        source_label = "Generated fallback history (synthetic)"

    if "Date" not in raw_data.columns:
        raise ValueError("BDI data must contain a 'Date' column")

    if "BDI" in raw_data.columns and "Price" not in raw_data.columns:
        history = raw_data.loc[:, ["Date", "BDI"]].copy()
        history["Date"] = pd.to_datetime(history["Date"], errors="coerce", dayfirst=True)
    elif "Price" in raw_data.columns:
        history = raw_data.loc[:, ["Date", "Price"]].copy()
        history["Date"] = pd.to_datetime(history["Date"], errors="coerce", dayfirst=True)
        history["BDI"] = pd.to_numeric(
            history.pop("Price").astype("string").str.replace(",", "", regex=False),
            errors="coerce",
        )
    else:
        raise ValueError("BDI data must contain either a 'Price' or 'BDI' column")

    history["BDI"] = pd.to_numeric(history["BDI"], errors="coerce")
    history = (
        history.dropna(subset=["Date", "BDI"])
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    history["Date"] = history["Date"].astype("datetime64[ns]")
    if history.empty:
        raise ValueError("BDI data contains no valid date and price observations")

    median_bdi = history["BDI"].median()
    if not np.isfinite(median_bdi) or median_bdi <= 0:
        raise ValueError("BDI prices must have a positive, finite median")

    history["Freight_Rate"] = (
        origin_data["base_rate_usd_mt"]
        * vessel_data["rate_mult"]
        * cargo_data["rate_mult"]
        * history["BDI"]
        / median_bdi
    )
    history["Demand_Index"] = 100.0 * history["BDI"] / median_bdi

    proxies = fetch_macro_proxies(
        history["Date"].min(),
        history["Date"].max(),
        cargo=cargo,
    )
    proxies["Date"] = pd.to_datetime(proxies["Date"]).astype("datetime64[ns]")
    history = pd.merge_asof(
        history.sort_values("Date"),
        proxies.sort_values("Date"),
        on="Date",
        direction="backward",
    )
    for column, fallback in (
        ("Bunker_Price", 75.0),
        ("USD_INR", 84.0),
        ("Copper_Price", 4.2),
    ):
        history[column] = (
            pd.to_numeric(history[column], errors="coerce")
            .ffill()
            .bfill()
            .fillna(fallback)
        )
    history["Cargo_Commodity"] = (
        pd.to_numeric(history["Cargo_Commodity"], errors="coerce")
        .ffill()
        .bfill()
        .fillna(history["Bunker_Price"])
    )

    day_of_year = history["Date"].dt.dayofyear
    seasonal = np.sin(2.0 * np.pi * (day_of_year - 1) / 365.25)
    history["Congestion_Index"] = (
        destination_data["congestion_base"] * (1.0 + 0.2 * seasonal)
    ).clip(lower=0.0, upper=1.0)
    live_tickers = proxies.attrs.get("live_tickers", [])
    history.attrs["macro_status"] = proxies.attrs.get(
        "macro_status", "Fallback values (yfinance unavailable)"
    )
    history.attrs["live_tickers"] = live_tickers
    history.attrs["brent_status"] = (
        "Live BZ=F" if "BZ=F" in live_tickers else "Fallback ($75.00; BZ=F unavailable)"
    )

    return history, source_label
