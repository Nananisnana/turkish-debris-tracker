"""Türk Bayrağı temalı Streamlit CSS."""

import streamlit as st

CUSTOM_CSS = """
<style>
    /* Ana arka plan */
    .stApp {
        background-color: #0a0a2e;
        color: #ffffff;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0d0d35;
        border-right: 2px solid #E30A17;
    }

    /* Metric kartları */
    div[data-testid="stMetric"] {
        background-color: #111144;
        border: 1px solid #1a1a5e;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 0 15px rgba(227, 10, 23, 0.1);
    }

    div[data-testid="stMetric"] label {
        color: #aaaacc !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 2rem !important;
    }

    /* Başlık */
    h1, h2, h3 {
        color: #ffffff !important;
    }

    /* Uyarı banner */
    .collision-warning {
        background: linear-gradient(90deg, #E30A17, #ff4444, #E30A17);
        color: white;
        padding: 12px 24px;
        border-radius: 8px;
        text-align: center;
        font-weight: bold;
        font-size: 1.2rem;
        animation: pulse 2s infinite;
        margin-bottom: 20px;
    }

    @keyframes pulse {
        0% { opacity: 1; box-shadow: 0 0 5px #E30A17; }
        50% { opacity: 0.85; box-shadow: 0 0 25px #E30A17; }
        100% { opacity: 1; box-shadow: 0 0 5px #E30A17; }
    }

    /* Güvenli badge */
    .safe-badge {
        background-color: #00cc44;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
    }

    /* Tehlike badge */
    .danger-badge {
        background-color: #E30A17;
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
    }

    /* Uyarı badge */
    .warning-badge {
        background-color: #ffaa00;
        color: black;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
    }

    /* Kart stili */
    .info-card {
        background-color: #111144;
        border: 1px solid #1a1a5e;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }

    /* Header banner */
    .header-banner {
        background: linear-gradient(135deg, #0a0a2e 0%, #1a1a5e 50%, #0a0a2e 100%);
        border: 1px solid #E30A17;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }

    /* Streamlit tab stilleri */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #111144;
        border-radius: 8px;
        color: white;
    }

    /* Selectbox */
    div[data-baseweb="select"] {
        background-color: #111144;
    }
</style>
"""


def apply_theme():
    """Streamlit sayfasına Türk uzay temasını uygula."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_header():
    """Ana başlık banner'ını göster."""
    st.markdown("""
    <div class="header-banner">
        <h1 style="margin:0; font-size:2.5rem;">☾ ★ UZAY KALKAN</h1>
        <p style="margin:5px 0 0 0; color:#aaaacc; font-size:1.1rem;">
            Uzay Çöpü Takip ve Çarpışma Önleme Sistemi | Türkiye Uzay Ajansı
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_collision_warning(count):
    """Çarpışma uyarı banner'ını göster."""
    if count > 0:
        st.markdown(f"""
        <div class="collision-warning">
            ⚠️ {count} AKTİF ÇARPIŞMA UYARISI TESPİT EDİLDİ ⚠️
        </div>
        """, unsafe_allow_html=True)


def risk_badge(level):
    """Risk seviyesine göre badge HTML döndür."""
    if level == "danger":
        return '<span class="danger-badge">⛔ TEHLİKE</span>'
    elif level == "warning":
        return '<span class="warning-badge">⚠️ UYARI</span>'
    else:
        return '<span class="safe-badge">✅ GÜVENLİ</span>'
