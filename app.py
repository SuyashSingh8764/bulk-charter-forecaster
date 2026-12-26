"""Executive dashboard for East Coast India dry-bulk charter decisions."""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    CARGO_TYPES,
    INDIA_PORTS,
    ORIGIN_PORTS,
    fetch_port_weather,
    load_bdi_data,
)
from insights import generate_ai_insights
from news_sentiment import fetch_shipping_news, summarize_news_sentiment
from optimizer import (
    evaluate_vessels,
    get_preferred_vessel,
    idle_scenario_advice,
)


DATA_PATH = Path(__file__).resolve().with_name("freightdata.csv")

st.set_page_config(
    page_title="Bulk charter forecaster",
    page_icon=":material/directions_boat:",
    layout="wide",
)


def _load_news_sentiment(cargo: str, destination: str) -> dict:
    return summarize_news_sentiment(fetch_shipping_news(cargo, destination))


def _news_insight_context(news_sentiment: dict) -> dict:
    return {
        "news_sentiment_score": news_sentiment["avg_score"],
        "news_sentiment_label": news_sentiment["label"],
        "disruption_count": news_sentiment["disruption_count"],
        "news_article_count": len(news_sentiment["articles"]),
        "news_headlines": [
            {
                "title": article["title"],
                "published": article["published"],
                "sentiment_score": article["sentiment_score"],
                "sentiment_label": article["sentiment_label"],
                "disruption_alert": article["disruption_alert"],
            }
            for article in news_sentiment["articles"][:5]
        ],
    }


def _format_usd(value: float) -> str:
    return f"${value:,.0f}"


def _compute_voyage_results(params: dict) -> dict:
    from model import train_and_forecast

    origin = params["origin"]
    destination = params["destination"]
    cargo = params["cargo"]
    cargo_mt = params["cargo_mt"]
    horizon_days = params["horizon_days"]

    weather = fetch_port_weather(destination)
    reference_rate = ORIGIN_PORTS[origin]["base_rate_usd_mt"]
    reference_vessels = evaluate_vessels(
        origin,
        destination,
        cargo_mt,
        reference_rate,
        cargo=cargo,
        delay_multiplier=weather["delay_multiplier"],
    )
    selected_vessel = get_preferred_vessel(reference_vessels)
    preferred_vessel = selected_vessel or "Panamax"
    reference_cost = reference_vessels.loc[
        reference_vessels["Vessel"].eq(preferred_vessel)
    ].iloc[0]
    demurrage_exposure_pct = (
        float(reference_cost["Est. Demurrage ($)"])
        / float(reference_cost["Freight Cost ($)"])
        * 100.0
    )
    market_data, source_label = load_bdi_data(
        origin,
        destination,
        preferred_vessel,
        cargo=cargo,
        csv_path=str(DATA_PATH),
        horizon_days=horizon_days,
    )
    forecast_result = train_and_forecast(
        market_data,
        horizon_days=horizon_days,
        cargo=cargo,
        preferred_vessel=preferred_vessel,
        origin=origin,
        destination=destination,
        vessel=preferred_vessel,
        weather_risk=weather["weather_risk"],
        congestion_idx=float(market_data["Congestion_Index"].iloc[-1]),
        demurrage_exposure_pct=demurrage_exposure_pct,
    )
    vessel_results = evaluate_vessels(
        origin,
        destination,
        cargo_mt,
        forecast_result["current_rate"],
        cargo=cargo,
        delay_multiplier=weather["delay_multiplier"],
    )
    latest = market_data.iloc[-1]
    idle_advice = idle_scenario_advice(
        float(latest["Demand_Index"]),
        float(latest["Congestion_Index"]),
        destination,
        weather_risk=weather["weather_risk"],
    )
    return {
        "weather": weather,
        "reference_vessels": reference_vessels,
        "selected_vessel": selected_vessel,
        "preferred_vessel": preferred_vessel,
        "market_data": market_data,
        "source_label": source_label,
        "forecast_result": forecast_result,
        "vessel_results": vessel_results,
        "idle_advice": idle_advice,
    }


st.title("Bulk charter forecaster", icon=":material/directions_boat:")
st.caption(
    "Dry-bulk freight outlook and vessel suitability for East Coast India ports"
)

origin_options = list(ORIGIN_PORTS)
destination_options = list(INDIA_PORTS)
cargo_options = list(CARGO_TYPES)
saved_params = st.session_state.get("voyage_params", {})

with st.sidebar:
    st.subheader("Voyage inputs")
    with st.form("voyage_form"):
        origin = st.selectbox(
            "Origin port / country",
            options=origin_options,
            index=origin_options.index(
                saved_params.get("origin", origin_options[0])
            ),
            key="voyage_origin",
        )
        destination = st.selectbox(
            "East Coast Indian port",
            options=destination_options,
            index=destination_options.index(
                saved_params.get("destination", "Paradip")
            ),
            key="voyage_destination",
        )
        cargo = st.selectbox(
            "Cargo type",
            options=cargo_options,
            index=cargo_options.index(
                saved_params.get("cargo", cargo_options[0])
            ),
            key="voyage_cargo",
        )
        st.caption(
            "Dry bulk only — oil/liquid bulk uses separate tanker indices (BDTI/BCTI)."
        )
        cargo_mt = st.number_input(
            "Cargo volume (MT)",
            min_value=15_000,
            max_value=300_000,
            value=saved_params.get("cargo_mt", 65_000),
            step=5_000,
            key="voyage_cargo_mt",
        )
        horizon_days = st.selectbox(
            "Forecast horizon",
            options=(7, 30, 60, 90),
            format_func=lambda days: f"{days} days",
            index=(7, 30, 60, 90).index(saved_params.get("horizon_days", 30)),
            key="voyage_horizon",
        )
        submitted = st.form_submit_button(
            "Generate Results",
            type="primary",
            width="stretch",
            key="generate_results",
        )

if submitted:
    params = {
        "origin": origin,
        "destination": destination,
        "cargo": cargo,
        "cargo_mt": cargo_mt,
        "horizon_days": horizon_days,
    }
    st.session_state["voyage_params"] = params
    st.session_state["results"] = None
    st.session_state.pop("ai_insights_result", None)
    try:
        with st.spinner("Loading forecast & live market data..."):
            st.session_state["results"] = _compute_voyage_results(params)
        st.session_state.pop("voyage_error", None)
    except (KeyError, OSError, ValueError, pd.errors.ParserError) as error:
        st.session_state["voyage_error"] = str(error)

results = st.session_state.get("results")
if results is None:
    if error := st.session_state.get("voyage_error"):
        st.error(
            f"Unable to build the freight outlook: {error}",
            icon=":material/error:",
        )
    else:
        st.info(
            "Configure your voyage parameters in the sidebar and click "
            "**Generate Results** to run the forecast."
        )
    st.stop()

voyage_params = st.session_state["voyage_params"]
origin = voyage_params["origin"]
destination = voyage_params["destination"]
cargo = voyage_params["cargo"]
cargo_mt = voyage_params["cargo_mt"]
horizon_days = voyage_params["horizon_days"]
weather = results["weather"]
reference_vessels = results["reference_vessels"]
selected_vessel = results["selected_vessel"]
preferred_vessel = results["preferred_vessel"]
market_data = results["market_data"]
source_label = results["source_label"]
forecast_result = results["forecast_result"]
vessel_results = results["vessel_results"]
idle_advice = results["idle_advice"]
latest = market_data.iloc[-1]

macro_status = market_data.attrs.get(
    "macro_status", "Macro proxy status unavailable"
)
if source_label == "Local CSV":
    source_name = DATA_PATH.name
else:
    source_name = source_label
st.caption(
    f"Source: {source_name} | {len(market_data):,} daily rows | "
    f"yfinance macro proxies: {macro_status} | Weather: {weather['status']}"
)
st.caption(
    f"Route: {origin} to {destination} | {cargo} | {cargo_mt:,.0f} MT | "
    f"{horizon_days}-day outlook"
)

recommended_vessel = (
    preferred_vessel if selected_vessel is not None else "Panamax (fallback)"
)
idle_status = idle_advice["status"]
weather_risk_rank = {"LOW": 0, "MODERATE": 1, "HIGH": 2}
combined_risk = max(
    (forecast_result["risk_level"], weather["weather_risk"]),
    key=weather_risk_rank.get,
)

st.subheader("Executive outlook")
first_row = st.columns(3)
first_row[0].metric(
    "Current est. spot rate",
    f"${forecast_result['current_rate']:,.2f}/MT",
    border=True,
    height="stretch",
)
first_row[1].metric(
    "Average forecast rate",
    f"${forecast_result['avg_future_rate']:,.2f}/MT",
    delta=f"{forecast_result['pct_change']:+.2f}%",
    delta_description=f"over {horizon_days} days vs. current",
    border=True,
    height="stretch",
)
first_row[2].metric(
    "Market entry timing",
    forecast_result["entry_signal"],
    border=True,
    height="stretch",
)

second_row = st.columns(3)
second_row[0].metric(
    "Auto-selected vessel",
    recommended_vessel,
    delta=(
        "Compatible"
        if selected_vessel is not None
        else "No compatible vessel; fallback"
    ),
    delta_color="off",
    border=True,
    height="stretch",
)
second_row[1].metric(
    "Risk level",
    combined_risk,
    delta=(
        f"{weather['weather_risk']} weather | "
        f"{forecast_result['volatility_pct']:.2f}% 30-day CV"
    ),
    delta_color="off",
    border=True,
    height="stretch",
)
second_row[2].metric(
    "Idle scenario status",
    idle_status,
    border=True,
    height="stretch",
)

st.subheader("Recommended action")
action_context = (
    f"Route: {origin} to {destination} | Cargo: {cargo} | "
    f"Cargo commodity 30-day change: "
    f"{forecast_result['cargo_30d_ret']:+.2f}% | "
    f"Bunker 30-day change: {forecast_result['bunker_30d_ret']:+.2f}% | "
    f"Port congestion: {forecast_result['congestion_idx']:.0%} | "
    f"Weather risk: {weather['weather_risk']}.\n\n"
)
weather_notice = (
    f" Open-Meteo indicates {weather['weather_risk'].lower()} weather risk; "
    "confirm safe routing and allow schedule slack."
    if weather["weather_risk"] in {"HIGH", "MODERATE"}
    else ""
)
if forecast_result["entry_signal"].startswith("LOCK IN / HEDGE"):
    st.success(
        action_context
        + "Consider fixing cover now. "
        + forecast_result["entry_reason"]
        + weather_notice,
        title=forecast_result["entry_signal"],
        icon=":material/trending_up:",
    )
elif forecast_result["entry_signal"].startswith("FAVOR SPOT EXPOSURE"):
    st.info(
        action_context
        + "Favor spot exposure and defer longer-dated cover where operationally "
        "acceptable. "
        + forecast_result["entry_reason"]
        + weather_notice,
        title=forecast_result["entry_signal"],
        icon=":material/trending_down:",
    )
else:
    st.info(
        action_context
        + "Consider a 50/50 split between contract and spot cover to balance "
        "rate exposure. "
        + forecast_result["entry_reason"]
        + weather_notice,
        title=forecast_result["entry_signal"],
        icon=":material/balance:",
    )

spot_exposure = forecast_result["current_rate"] * cargo_mt
forecast_spot_exposure = forecast_result["avg_future_rate"] * cargo_mt
exposure_change = forecast_spot_exposure - spot_exposure
st.markdown("**Contract vs. spot exposure for selected cargo**")
exposure_columns = st.columns(3)
exposure_columns[0].metric(
    "Contract at current estimate",
    _format_usd(spot_exposure),
    border=True,
)
exposure_columns[1].metric(
    "Spot at average forecast",
    _format_usd(forecast_spot_exposure),
    border=True,
)
exposure_columns[2].metric(
    "Forecast exposure change",
    f"{'-' if exposure_change < 0 else '+'}{_format_usd(abs(exposure_change))}",
    delta="Forecast minus current contract",
    delta_color="off",
    border=True,
)
st.caption(
    "Exposure is an indicative rate multiplied by cargo; it excludes port, fuel, "
    "financing, and other voyage costs."
)

st.subheader("Freight-rate outlook")
chart_start = market_data["Date"].max() - pd.Timedelta(days=180)
historical = market_data.loc[
    market_data["Date"] >= chart_start, ["Date", "Freight_Rate"]
].sort_values("Date")
forecast_df = forecast_result["forecast_df"]
figure = go.Figure()
figure.add_trace(
    go.Scatter(
        x=historical["Date"],
        y=historical["Freight_Rate"],
        mode="lines",
        name="Historical rate",
        line={"width": 2.5},
        hovertemplate="%{x|%d %b %Y}<br>$%{y:,.2f}/MT<extra></extra>",
    )
)
forecast_dates = [historical["Date"].iloc[-1], *forecast_df["Date"].tolist()]
mae = float(forecast_result["forecast_mae"])
forecast_anchor_rate = float(historical["Freight_Rate"].iloc[-1])
figure.add_trace(
    go.Scatter(
        x=forecast_dates,
        y=[forecast_anchor_rate + mae, *forecast_df["Upper_Bound"].tolist()],
        mode="lines",
        line={"width": 0},
        hoverinfo="skip",
        showlegend=False,
    )
)
figure.add_trace(
    go.Scatter(
        x=forecast_dates,
        y=[
            max(0.0, forecast_anchor_rate - mae),
            *forecast_df["Lower_Bound"].tolist(),
        ],
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(128, 128, 128, 0.18)",
        name="±1 holdout MAE",
        hoverinfo="skip",
    )
)
figure.add_trace(
    go.Scatter(
        x=forecast_dates,
        y=[
            forecast_anchor_rate,
            *forecast_df["Forecast_Rate"].astype(float).tolist(),
        ],
        mode="lines",
        name="Ensemble forecast",
        line={"dash": "dash", "width": 2.5},
        hovertemplate="%{x|%d %b %Y}<br>$%{y:,.2f}/MT<extra></extra>",
    )
)
figure.update_layout(
    xaxis_title="Date",
    yaxis_title="Estimated freight rate (USD/MT)",
    hovermode="x unified",
    legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    margin={"l": 10, "r": 10, "t": 30, "b": 10},
)
st.plotly_chart(
    figure,
    width="stretch",
    alt=(
        f"Historical freight rate over the last 180 days and a dashed "
        f"{horizon_days}-day ensemble forecast with its holdout-MAE range"
    ),
)

selected_reference = reference_vessels.loc[
    reference_vessels["Vessel"].eq(preferred_vessel)
].iloc[0]
selected_cost = vessel_results.loc[
    vessel_results["Vessel"].eq(preferred_vessel)
].iloc[0]
rejected_vessels = []
for _, row in reference_vessels.iterrows():
    if row["Vessel"] == preferred_vessel:
        continue
    if row["Compatible"] != "YES":
        reason = row["Constraint Issues"]
    elif row["Cargo Fit"] != "YES":
        reason = f"{cargo} prefers its listed cargo-fit vessel classes"
    else:
        reason = (
            f"Ranked below {preferred_vessel} on estimated cost "
            f"(${row['Total Cost ($)']:,.0f})"
        )
    rejected_vessels.append({"vessel": row["Vessel"], "reason": reason})

if selected_vessel is None:
    vessel_rationale = (
        "No vessel met the origin and destination limits; Panamax is shown as "
        f"a fallback, with constraints: {selected_reference['Constraint Issues']}."
    )
elif selected_reference["Cargo Fit"] == "YES":
    vessel_rationale = (
        f"{preferred_vessel} was auto-selected as the highest-ranked compatible "
        "vessel in the cargo-fit class, with reference-rate total cost "
        f"${selected_reference['Total Cost ($)']:,.0f}."
    )
else:
    vessel_rationale = (
        f"{preferred_vessel} was auto-selected as the lowest-cost compatible "
        "option, although its cargo fit is sub-optimal; reference-rate total "
        f"cost was ${selected_reference['Total Cost ($)']:,.0f}."
    )

ensemble_mae = float(
    forecast_result["metrics"].loc[
        forecast_result["metrics"]["Model"].eq("Ensemble (Avg 3)"),
        "Holdout MAE ($/MT)",
    ].iloc[0]
)
insight_context = {
    "origin": origin,
    "destination": destination,
    "cargo": cargo,
    "cargo_mt": cargo_mt,
    "vessel": recommended_vessel,
    "horizon_days": horizon_days,
    "current_rate": forecast_result["current_rate"],
    "avg_future_rate": forecast_result["avg_future_rate"],
    "pct_change": forecast_result["pct_change"],
    "entry_signal": forecast_result["entry_signal"],
    "forecast_model": forecast_result["forecast_model"],
    "beats_baseline": forecast_result["beats_baseline"],
    "baseline_mae": forecast_result["baseline_mae"],
    "ensemble_mae": ensemble_mae,
    "risk_level": combined_risk,
    "volatility_pct": forecast_result["volatility_pct"],
    "weather_risk": weather["weather_risk"],
    "wave_height_m": weather["wave_height_m"],
    "wind_speed_kmh": weather["wind_speed_kmh"],
    "congestion_idx": float(latest["Congestion_Index"]),
    "demand_idx": float(latest["Demand_Index"]),
    "usd_inr": float(latest["USD_INR"]),
    "bunker_price": float(latest["Bunker_Price"]),
    "cargo_commodity": float(latest["Cargo_Commodity"]),
    "cargo_ticker": CARGO_TYPES[cargo]["ticker"],
    "stowage_m3_mt": CARGO_TYPES[cargo]["stowage_m3_mt"],
    "freight_cost": float(selected_cost["Freight Cost ($)"]),
    "demurrage_cost": float(selected_cost["Est. Demurrage ($)"]),
    "total_cost": float(selected_cost["Total Cost ($)"]),
    "rejected_vessels": rejected_vessels,
    "vessel_rationale": vessel_rationale,
}
insight_context_key = hashlib.sha256(
    json.dumps(insight_context, sort_keys=True, default=str).encode("utf-8")
).hexdigest()

optimization_tab, accuracy_tab, mitigation_tab, insights_tab = st.tabs(
    [
        "Vessel Type Optimization",
        "Model Accuracy (Walk-Forward)",
        "Idle & Risk Mitigation",
        "AI Insights",
    ],
    on_change="rerun",
    key="dashboard_tabs",
)

with optimization_tab:
    st.caption(
        "Compatible, cargo-fit vessel classes are ranked first; cost includes "
        "estimated freight and congestion waiting/demurrage."
    )
    st.dataframe(
        vessel_results,
        column_config={
            "Compatible": st.column_config.TextColumn("Compatible"),
            "Cargo Fit": st.column_config.TextColumn("Cargo fit"),
            "Constraint Issues": st.column_config.TextColumn(
                "Constraint issues", width="large"
            ),
            "Sailing Days": st.column_config.NumberColumn(
                "Sailing days", format="%.1f"
            ),
            "Discharge Days": st.column_config.NumberColumn(
                "Discharge days", format="%.1f"
            ),
            "Wait Days": st.column_config.NumberColumn(
                "Wait days", format="%.1f"
            ),
            "Total Turnaround Days": st.column_config.NumberColumn(
                "Turnaround days", format="%.1f"
            ),
            "Est. Rate ($/MT)": st.column_config.NumberColumn(
                "Est. rate ($/MT)", format="$%.2f"
            ),
            "Freight Cost ($)": st.column_config.NumberColumn(
                "Freight cost", format="dollar"
            ),
            "Est. Demurrage ($)": st.column_config.NumberColumn(
                "Est. demurrage", format="dollar"
            ),
            "Total Cost ($)": st.column_config.NumberColumn(
                "Total cost", format="dollar"
            ),
        },
        hide_index=True,
        alt="Vessel compatibility, voyage schedule, freight, waiting, and total cost estimates",
    )

with accuracy_tab:
    st.caption(
        "Walk-forward validation uses three chronological folds within the "
        "training period, purged by the forecast horizon; holdout labels are "
        "split chronologically by target date. Ridge drives the projected path; "
        "accuracy is 100 minus holdout MAPE."
    )
    selected_accuracy = float(
        forecast_result["metrics"]
        .loc[
            forecast_result["metrics"]["Model"].eq(
                forecast_result["forecast_model"]
            ),
            "Accuracy (%)",
        ]
        .iloc[0]
    )
    baseline_accuracy = float(
        forecast_result["metrics"]
        .loc[
            forecast_result["metrics"]["Model"].eq("Naive Persistence Baseline"),
            "Accuracy (%)",
        ]
        .iloc[0]
    )
    st.metric(
        f"{forecast_result['forecast_model']} holdout accuracy",
        f"{selected_accuracy:.2f}%",
        delta=f"{selected_accuracy - baseline_accuracy:+.2f} pp vs. Naive Baseline",
        delta_color="off",
        border=True,
    )
    if forecast_result["beats_baseline"]:
        st.badge(
            f"{forecast_result['forecast_model']} beats Naive Persistence Baseline",
            icon=":material/check_circle:",
            color="green",
        )
    else:
        st.badge(
            f"{forecast_result['forecast_model']} does not beat "
            "Naive Persistence Baseline",
            icon=":material/info:",
            color="orange",
        )
    st.dataframe(
        forecast_result["metrics"],
        column_config={
            "Walk-Forward MAE ($/MT)": st.column_config.NumberColumn(
                "Walk-forward MAE ($/MT)", format="$%.3f"
            ),
            "Holdout MAE ($/MT)": st.column_config.NumberColumn(
                "Holdout MAE ($/MT)", format="$%.3f"
            ),
            "Holdout MAPE (%)": st.column_config.NumberColumn(
                "Holdout MAPE (%)", format="%.2f%%"
            ),
            "Accuracy (%)": st.column_config.NumberColumn(
                "Accuracy (%)", format="%.2f%%"
            ),
        },
        hide_index=True,
        alt="Walk-forward and holdout forecast error and accuracy for candidate models and the baseline",
    )

with mitigation_tab:
    if idle_status != "OPTIMAL UTILIZATION":
        st.warning(
            idle_advice["action"],
            title=idle_status,
            icon=":material/warning:",
        )
    else:
        st.success(
            idle_advice["action"],
            title=idle_status,
            icon=":material/check_circle:",
        )

    demand_column, congestion_column, weather_risk_column = st.columns(3)
    demand_column.metric(
        "Demand index",
        f"{float(latest['Demand_Index']):.1f}",
        delta="Idle-risk threshold: 88",
        delta_color="off",
        border=True,
    )
    congestion_column.metric(
        "Congestion index",
        f"{float(latest['Congestion_Index']):.0%}",
        delta="Waiting-risk threshold: above 55%",
        delta_color="off",
        border=True,
    )
    weather_risk_column.metric(
        "Weather risk",
        weather["weather_risk"],
        delta=weather["status"],
        delta_color="off",
        border=True,
    )

    wave_height = weather["wave_height_m"]
    wind_speed = weather["wind_speed_kmh"]
    wave_value = f"{wave_height:.1f} m" if wave_height is not None else "Unavailable"
    wind_value = f"{wind_speed:.1f} km/h" if wind_speed is not None else "Unavailable"
    wave_column, wind_column, stowage_column = st.columns(3)
    wave_column.metric("Wave height", wave_value, border=True)
    wind_column.metric("Wind speed", wind_value, border=True)
    stowage_column.metric(
        "Stowage factor",
        f"{CARGO_TYPES[cargo]['stowage_m3_mt']:.2f} m³/MT",
        border=True,
    )
    live_tickers = set(market_data.attrs.get("live_tickers", []))
    cargo_ticker = CARGO_TYPES[cargo]["ticker"]
    commodity_column, currency_column, bunker_column = st.columns(3)
    commodity_column.metric(
        f"Cargo commodity ({cargo_ticker})",
        f"${float(latest['Cargo_Commodity']):,.2f}",
        delta="Live close" if cargo_ticker in live_tickers else "Fallback proxy",
        delta_color="off",
        border=True,
    )
    currency_column.metric(
        "USD/INR",
        f"{float(latest['USD_INR']):,.2f}",
        delta="INR per USD",
        delta_color="off",
        border=True,
    )
    bunker_column.metric(
        "Bunker proxy (BZ=F)",
        f"${float(latest['Bunker_Price']):,.2f}",
        delta="USD per barrel",
        delta_color="off",
        border=True,
    )
    if mitigation_tab.open:
        news_sentiment = _load_news_sentiment(cargo, destination)
        st.subheader("Live Maritime News Sentiment")
        st.metric(
            "Headline sentiment",
            news_sentiment["label"],
            delta=(
                f"Average score {news_sentiment['avg_score']:+.2f} | "
                f"{news_sentiment['disruption_count']} disruption alerts"
            ),
            delta_color="off",
            border=True,
        )
        news_articles = news_sentiment["articles"][:5]
        if not news_articles:
            st.caption("No current headlines are available from Google News RSS.")
        else:
            for index, article in enumerate(news_articles):
                link = str(article.get("link", ""))
                parsed_link = urlparse(link)
                title = str(article.get("title", "Untitled shipping headline"))
                if len(title) > 180:
                    title = f"{title[:177]}..."
                if parsed_link.scheme in {"http", "https"} and parsed_link.netloc:
                    st.link_button(
                        title,
                        link,
                        key=f"shipping_news_{index}",
                        icon=":material/open_in_new:",
                        width="stretch",
                    )
                else:
                    st.markdown(f"**{title}**")
                disruption_status = (
                    "Disruption alert"
                    if article.get("disruption_alert", False)
                    else "No disruption alert"
                )
                st.caption(
                    f"{article.get('published', 'Unknown date')} | "
                    f"{article.get('sentiment_label', 'Neutral')} "
                    f"({float(article.get('sentiment_score', 0.0)):+.2f}) | "
                    f"{disruption_status}"
                )
    st.caption(
        f"30-day market volatility is {forecast_result['volatility_pct']:.2f}% "
        f"CV ({forecast_result['risk_level']} risk)."
    )

with insights_tab:
    st.caption(
        "Generate an on-demand chartering briefing. Gemini is optional; local "
        "smart analytics remain available without an API key."
    )
    if st.button(
        "Generate AI Insights",
        icon=":material/auto_awesome:",
        key="generate_ai_insights",
    ):
        with st.spinner("Preparing the chartering briefing..."):
            news_sentiment = _load_news_sentiment(cargo, destination)
            ai_context = {
                **insight_context,
                **_news_insight_context(news_sentiment),
            }
            insight_text, engine_label = generate_ai_insights(ai_context)
        st.session_state["ai_insights_result"] = {
            "context_key": insight_context_key,
            "text": insight_text,
            "engine": engine_label,
        }

    saved_insights = st.session_state.get("ai_insights_result")
    if (
        isinstance(saved_insights, dict)
        and saved_insights.get("context_key") == insight_context_key
    ):
        engine_label = saved_insights["engine"]
        st.caption("Insight engine")
        st.badge(
            engine_label,
            icon=(
                ":material/auto_awesome:"
                if engine_label == "Gemini AI (Live)"
                else ":material/analytics:"
            ),
            color="green" if engine_label == "Gemini AI (Live)" else "blue",
        )
        st.markdown(saved_insights["text"])
    else:
        st.info("Select **Generate AI Insights** to create the voyage briefing.")

st.caption(
    "Decision support only. Forecasts and cost estimates are indicative, not "
    "firm charter offers."
)
