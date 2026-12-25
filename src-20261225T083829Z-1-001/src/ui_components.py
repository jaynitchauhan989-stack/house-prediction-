"""Reusable UI component helpers for ESTATELY — Smart House Price Prediction System."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import CURRENCY_SYMBOL, PROJECT_ROOT

STYLE_CSS_PATH = PROJECT_ROOT / "assets" / "style.css"
HERO_ASSET_PATH = PROJECT_ROOT / "assets" / "hero_property.jpg"


def load_custom_css(css_path: Path = STYLE_CSS_PATH) -> None:
    """Inject external custom CSS from assets/style.css into the Streamlit app."""
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def render_sidebar_branding() -> None:
    """Render the compact ESTATELY brand header in the sidebar."""
    st.markdown(
        """
        <div class="est-brand">
            <div class="est-brand-mark">
                <span class="est-brand-dot"></span>
                ESTATELY
            </div>
            <div class="est-brand-sub">Smart Property Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_nav_group(label: str) -> None:
    """Render an uppercase navigation group label inside the sidebar."""
    st.markdown(f'<div class="est-nav-group">{escape(label)}</div>', unsafe_allow_html=True)


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a clean editorial page header."""
    st.markdown(
        f"""
        <div class="est-page-header">
            <div class="est-eyebrow">{escape(eyebrow)}</div>
            <h1 class="est-page-title">{escape(title)}</h1>
            <p class="est-page-subtitle">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(eyebrow: str, title: str, subtitle: str = "") -> None:
    """Render a consistent section heading with optional eyebrow and subtitle."""
    sub_html = f'<div class="est-section-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="est-section-head">
            <div class="est-eyebrow">{escape(eyebrow)}</div>
            <h2 class="est-section-title">{escape(title)}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", highlight: bool = False) -> None:
    """Render an architectural KPI card with subtle border and optional soft sage surface."""
    cls = "est-kpi-card highlight" if highlight else "est-kpi-card"
    sub_html = f'<div class="est-kpi-sub">{escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="est-kpi-label">{escape(label)}</div>
            <div class="est-kpi-value">{escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_badges(badges: list[tuple[str, str]]) -> None:
    """Render inline pill badges summarizing key attributes or model indicators."""
    html_items = "".join(
        f'<span class="est-badge"><strong>{escape(k)}:</strong> {escape(v)}</span>'
        for k, v in badges
    )
    st.markdown(f"<div>{html_items}</div>", unsafe_allow_html=True)


def render_prediction_result_card(record: dict[str, Any]) -> None:
    """Render the signature ESTATELY property valuation result card."""
    st.markdown(
        f"""
        <div class="est-prediction-card">
            <div class="est-eyebrow">Estimated Market Valuation ({escape(record['market_tier'])})</div>
            <div class="est-prediction-price">{CURRENCY_SYMBOL}{record['predicted_price']:,.0f}</div>
            <div class="est-prediction-meta">
                <strong>Selected Model:</strong> {escape(record['model_used'])} &nbsp;·&nbsp;
                <strong>Held-Out MAE:</strong> ±{CURRENCY_SYMBOL}{record['model_mae']:,.0f} &nbsp;·&nbsp;
                <strong>Typical Range:</strong> {CURRENCY_SYMBOL}{record['typical_error_low']:,.0f} – {CURRENCY_SYMBOL}{record['typical_error_high']:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean bordered empty-state placeholder."""
    st.markdown(
        f"""
        <div class="est-empty-state">
            <div class="est-empty-title">{escape(title)}</div>
            <div class="est-empty-msg">{escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chart_caption(text: str) -> None:
    """Render a subtle sage-accented explanation under charts."""
    st.markdown(f'<div class="est-chart-caption">{escape(text)}</div>', unsafe_allow_html=True)


def render_form_section_label(text: str) -> None:
    """Render a structured form section header."""
    st.markdown(f'<div class="est-form-section">{escape(text)}</div>', unsafe_allow_html=True)
