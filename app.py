"""☾ ★ UZAY KALKAN - Ana Streamlit Uygulaması."""

import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from viz.theme import apply_theme, render_header
from core import get_system_state

# Sayfa konfigürasyonu
st.set_page_config(
    page_title="☾ ★ UZAY KALKAN",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

# Merkezi veri yükleme
with st.spinner("☾ ★ UZAY KALKAN sistemi başlatılıyor... ML modeli eğitiliyor, yörüngeler hesaplanıyor..."):
    state = get_system_state()

stats = state["stats"]

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:20px 0;">
        <h2 style="margin:0;">☾ ★</h2>
        <h3 style="margin:5px 0; color:#E30A17;">UZAY KALKAN</h3>
        <p style="color:#aaaacc; font-size:0.85rem;">
            Uzay Çöpü Takip ve<br>Çarpışma Önleme Sistemi
        </p>
        <hr style="border-color:#1a1a5e;">
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🛰️ Sistem Durumu")
    st.success(f"✅ {stats['num_satellites']} uydu takipte")
    st.info(f"📊 {stats['num_debris']} çöp parçası izleniyor")

    if stats["num_warnings"] > 0:
        st.error(f"⚠️ {stats['num_warnings']} aktif çarpışma uyarısı!")
    else:
        st.success("✅ Aktif uyarı yok")

    st.markdown(f"""
    ---
    **ML Model:** {state['ml_results']['best_model_name']}
    **Conjunction:** {stats['num_conjunctions']} yakın geçiş
    **En Yakın:** {stats['closest_distance_km']:.1f} km

    ---
    <p style="color:#666688; font-size:0.75rem; text-align:center;">
        Türkiye Uzay Ajansı | Hackathon 2026
    </p>
    """, unsafe_allow_html=True)

# Ana sayfa
render_header()

st.markdown("""
> **Hoş geldiniz!** Sol menüden sayfalara erişebilirsiniz:
> - **Dashboard** — Genel bakış ve KPI'lar
> - **3D Globe** — Dünya üzerinde canlı uydu ve çöp görselleştirmesi
> - **Image Detection** — Teleskop görüntüsünden çöp tespiti
> - **Collision Analysis** — Yakın geçiş analizi ve manevra planlama
> - **Model Detayları** — ML model metrikleri ve açıklanabilirlik
""")

# Gerçek KPI metrikleri
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🛰️ Aktif Uydular", stats["num_satellites"])
with col2:
    st.metric("🔴 Takip Edilen Çöp", stats["num_debris"])
with col3:
    st.metric("⚠️ Aktif Uyarı", stats["num_warnings"])
with col4:
    st.metric("📏 En Yakın Geçiş", f"{stats['closest_distance_km']:.1f} km")
