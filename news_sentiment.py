"""Google News RSS retrieval and headline sentiment scoring."""

import logging
import math
import re
from urllib.parse import quote_plus

import requests
import streamlit as st


logger = logging.getLogger(__name__)
DISRUPTION_PATTERN = re.compile(
    r"\b(?:strike|congestion|cyclone|monsoon|ban|sanction|blockade|delay|"
    r"red\s+sea|hormuz)\w*\b",
    re.IGNORECASE,
)


def _sentiment_label(score: float) -> str:
    if score >= 0.05 or math.isclose(score, 0.05, abs_tol=1e-12):
        return "Bullish / Firming"
    if score <= -0.05 or math.isclose(score, -0.05, abs_tol=1e-12):
        return "Bearish / Softening"
    return "Neutral"


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_shipping_news(
    cargo: str = "coal",
    destination: str = "India",
    max_items: int = 8,
) -> list[dict]:
    """Fetch and score recent maritime headlines from Google News RSS."""
    limit = max(0, int(max_items))
    if limit == 0:
        return []

    query = f"{cargo} shipping OR Baltic Dry Index OR {destination} port"
    url = (
        "https://news.google.com/rss/search"
        f"?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    )
    try:
        import feedparser
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        response = requests.get(
            url,
            headers={"User-Agent": "bulk-charter-forecaster/1.0"},
            timeout=5,
        )
        response.raise_for_status()
        feed = feedparser.parse(response.content)
        analyzer = SentimentIntensityAnalyzer()
        articles = []
        for entry in feed.entries[:limit]:
            title = str(entry.get("title", "")).strip()
            if not title:
                continue

            summary = str(entry.get("summary", ""))
            score = float(analyzer.polarity_scores(title)["compound"])
            searchable_text = f"{title} {summary}"
            articles.append(
                {
                    "title": title,
                    "published": str(
                        entry.get("published") or entry.get("updated") or "Unknown"
                    ),
                    "link": str(entry.get("link", "")),
                    "sentiment_score": score,
                    "sentiment_label": _sentiment_label(score),
                    "disruption_alert": bool(
                        DISRUPTION_PATTERN.search(searchable_text)
                    ),
                }
            )
        return articles
    except Exception as error:
        logger.warning(
            "Shipping news retrieval failed (%s); returning no headlines",
            type(error).__name__,
        )
        return []


def summarize_news_sentiment(articles: list[dict]) -> dict:
    """Summarize headline polarity and count maritime disruption alerts."""
    scores = []
    for article in articles:
        try:
            score = float(article["sentiment_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score):
            scores.append(score)

    avg_score = float(sum(scores) / len(scores)) if scores else 0.0
    return {
        "avg_score": avg_score,
        "label": _sentiment_label(avg_score),
        "disruption_count": sum(
            bool(article.get("disruption_alert", False)) for article in articles
        ),
        "articles": articles,
    }
