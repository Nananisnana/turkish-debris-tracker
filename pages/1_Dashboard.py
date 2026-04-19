"""☾ ★ UZAY KALKAN - Ana Dashboard."""

import streamlit as st
import sys, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TURKISH_SATELLITES
from viz.theme import apply_theme, render_header, render_collision_warning
from core import get_system_state
from ml.predictor import RISK_LABELS, RISK_COLORS

st.set_page_config(page_title="Dashboard - UZAY KALKAN", page_icon="🛰️", layout="wide")
apply_theme()
render_header()

# Merkezi veri
with st.spinner("🛰️ Veriler yükleniyor..."):
    state = get_system_state()

stats = state["stats"]
positions = state["positions"]
warnings = state["warnings"]

# Çarpışma uyarısı (gerçek sayı)
render_collision_warning(stats["num_warnings"])

# KPI Kartları
st.markdown("### 📊 Sistem Genel Bakış")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("🛰️ Aktif Türk Uyduları", stats["num_satellites"])
with col2:
    st.metric("🔴 Takip Edilen Çöp", stats["num_debris"])
with col3:
    st.metric("⚠️ Aktif Çarpışma Uyarısı", stats["num_warnings"],
              delta_color="inverse")
with col4:
    st.metric("📏 En Yakın Geçiş", f"{stats['closest_distance_km']:.1f} km",
              delta_color="inverse")

st.markdown("---")

# Uydu Durum Tablosu
st.markdown("### 🛰️ Türk Uyduları Durumu")

sat_data = []
for name, info in TURKISH_SATELLITES.items():
    pos = positions.get(name, {})
    sat_data.append({
        "Uydu": name,
        "Tip": info["type"],
        "Yörünge": info["orbit"],
        "Yükseklik (km)": f"{pos.get('alt', 0):.0f}",
        "Hız (km/s)": f"{pos.get('speed_km_s', 0):.2f}",
        "Periyot (dk)": f"{pos.get('period_min', 0):.1f}",
        "Fırlatma": info["launch"],
        "Durum": "🟢 Aktif",
    })

df = pd.DataFrame(sat_data)
st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("---")

# Yakın Geçiş Uyarıları (ML'den gerçek veri)
st.markdown("### ⚠️ Çarpışma Uyarıları (ML Tahminli)")

if warnings:
    warnings_data = []
    for w in warnings[:10]:  # İlk 10
        pred = w["ml_prediction"]
        warnings_data.append({
            "Uydu": w["satellite"],
            "Çöp ID": w["debris_id"],
            "Mesafe (km)": f"{w['min_distance_km']:.2f}",
            "TCA": w["tca"].strftime("%Y-%m-%d %H:%M UTC"),
            "Hız (km/s)": f"{w['relative_velocity']:.2f}",
            "ML Risk": pred["risk_label"],
            "ML Olasılık": pred["percentage"],
            "Güven": f"%{pred['confidence']*100:.0f}",
        })

    df_warnings = pd.DataFrame(warnings_data)
    st.dataframe(df_warnings, use_container_width=True, hide_index=True)
else:
    all_conjs = state["all_conjunctions_flat"]
    if all_conjs:
        st.success(f"✅ {len(all_conjs)} yakın geçiş tespit edildi, hiçbiri yüksek riskli değil.")
    else:
        st.success("✅ 24 saat içinde yakın geçiş tespit edilmedi.")

# Grafikler
st.markdown("---")
st.markdown("### 📈 Analiz Grafikleri")

col1, col2 = st.columns(2)

with col1:
    orbit_types = ["LEO", "GEO"]
    counts = [
        sum(1 for s in TURKISH_SATELLITES.values() if s["orbit"] == "LEO"),
        sum(1 for s in TURKISH_SATELLITES.values() if s["orbit"] == "GEO"),
    ]
    fig_pie = go.Figure(data=[go.Pie(
        labels=orbit_types, values=counts,
        marker=dict(colors=['#00ccff', '#ffcc00']),
        hole=0.4,
    )])
    fig_pie.update_layout(
        title="Yörünge Tipi Dağılımı",
        paper_bgcolor='#0a0a2e', plot_bgcolor='#0a0a2e',
        font=dict(color='white'), height=350,
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    # Conjunction risk dağılımı
    all_conjs = state["all_conjunctions_flat"]
    if all_conjs:
        # RISK_LABELS: {0: "Güvenli", 1: "Düşük", 2: "Yüksek", 3: "Kritik"}
        ordered_labels = [RISK_LABELS[i] for i in sorted(RISK_LABELS.keys())]
        ordered_colors = [RISK_COLORS[i] for i in sorted(RISK_COLORS.keys())]
        risk_counts = {label: 0 for label in ordered_labels}

        for c in all_conjs:
            if "ml_prediction" in c:
                label = c["ml_prediction"]["risk_label"]
                if label in risk_counts:
                    risk_counts[label] += 1

        fig_risk = go.Figure(data=[go.Bar(
            x=list(risk_counts.keys()),
            y=list(risk_counts.values()),
            marker_color=ordered_colors,
        )])
        fig_risk.update_layout(
            title="Yakın Geçiş Risk Dağılımı (ML)",
            paper_bgcolor='#0a0a2e', plot_bgcolor='#0d0d35',
            font=dict(color='white'), height=350,
            xaxis=dict(gridcolor='#1a1a5e'),
            yaxis=dict(gridcolor='#1a1a5e'),
        )
        st.plotly_chart(fig_risk, use_container_width=True)
    else:
        types = list(set(s["type"] for s in TURKISH_SATELLITES.values()))
        type_counts = [sum(1 for s in TURKISH_SATELLITES.values() if s["type"] == t) for t in types]
        fig_bar = go.Figure(data=[go.Bar(
            x=types, y=type_counts,
            marker_color=['#E30A17', '#00ccff', '#ffcc00', '#00ff66'][:len(types)],
        )])
        fig_bar.update_layout(
            title="Uydu Tipi Dağılımı",
            paper_bgcolor='#0a0a2e', plot_bgcolor='#0d0d35',
            font=dict(color='white'), height=350,
        )
        st.plotly_chart(fig_bar, use_container_width=True)
