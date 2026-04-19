"""☾ ★ UZAY KALKAN - 3D Dünya Görselleştirmesi."""

import streamlit as st
import sys, os
import numpy as np
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TURKISH_SATELLITES, SAT_COLORS
from viz.theme import apply_theme, render_header
from viz.globe3d import (
    create_earth_sphere, create_orbit_trace, create_satellite_marker,
    create_debris_cloud, build_globe_figure, create_conjunction_marker
)
from core import get_system_state
from orbital.propagator import propagate, propagate_range, get_orbital_period
from ml.predictor import RISK_COLORS

st.set_page_config(page_title="3D Globe - UZAY KALKAN", page_icon="🌍", layout="wide")
apply_theme()
render_header()

st.markdown("### 🌍 3D Uydu ve Uzay Çöpü Haritası")

# Merkezi veri
with st.spinner("🌍 Veriler yükleniyor..."):
    state = get_system_state()

satellites = state["satellites"]
debris = state["debris"]
warnings = state["warnings"]


@st.cache_data(ttl=120)
def compute_orbits(_satellites, selected_sats, duration_minutes=90):
    now = datetime.utcnow()
    orbits = {}
    current_positions = {}

    for name in selected_sats:
        if name not in _satellites:
            continue
        sat = _satellites[name]
        period = get_orbital_period(sat)
        duration = duration_minutes or period
        result = propagate_range(sat, now, now + timedelta(minutes=duration), step_minutes=2.0)
        if len(result["positions"]) > 0:
            orbits[name] = result["positions"]
            current_positions[name] = result["positions"][0]

    return orbits, current_positions


@st.cache_data(ttl=120, show_spinner=False)
def compute_debris_positions(_debris):
    now = datetime.utcnow()
    positions = []
    sizes = []
    for debris_id, info in _debris.items():
        pos, _ = propagate(info["satrec"], now)
        if pos is not None:
            positions.append(pos)
            sizes.append(info.get("size_cm", 10))
    return np.array(positions) if positions else np.array([]), np.array(sizes) if sizes else np.array([])


# Sidebar kontrolleri
with st.sidebar:
    st.markdown("### 🎛️ Görselleştirme Kontrolleri")
    show_orbits = st.checkbox("Yörüngeleri Göster", value=True)
    show_debris = st.checkbox("Uzay Çöpünü Göster", value=True)
    show_labels = st.checkbox("Uydu Etiketleri", value=True)
    show_conjunctions = st.checkbox("Yakın Geçişleri Göster", value=True)
    st.markdown("---")
    selected_sats = st.multiselect(
        "Gösterilecek Uydular",
        list(TURKISH_SATELLITES.keys()),
        default=list(TURKISH_SATELLITES.keys()),
    )
    orbit_duration = st.slider("Yörünge Süresi (dk)", 30, 1500, 90, 30)

# Hesaplamalar
with st.spinner("🌍 3D model hesaplanıyor..."):
    orbits, current_positions = compute_orbits(satellites, tuple(selected_sats), orbit_duration)
    debris_positions, debris_sizes = compute_debris_positions(debris)

# 3D Figure oluştur
earth = create_earth_sphere()
traces = []

if show_orbits:
    for name, positions in orbits.items():
        trace = create_orbit_trace(positions, name, SAT_COLORS.get(name))
        if trace:
            traces.append(trace)

if show_labels:
    for name, pos in current_positions.items():
        marker = create_satellite_marker(pos, name, SAT_COLORS.get(name))
        traces.append(marker)

if show_debris and len(debris_positions) > 0:
    cloud = create_debris_cloud(debris_positions, debris_sizes)
    if cloud:
        traces.append(cloud)

# Gerçek conjunction marker'lar (ML risk rengine göre)
if show_conjunctions:
    for w in warnings[:10]:  # En tehlikeli 10 yakın geçiş
        risk_num = w["ml_prediction"]["risk_level_num"]
        risk_color = RISK_COLORS.get(risk_num, "#ffaa00")

        if w.get("sat_position") is not None:
            conj_marker = create_conjunction_marker(
                w["sat_position"],
                w["satellite"],
                w["debris_id"],
                w["min_distance_km"],
            )
            traces.append(conj_marker)

    # Uyarı olmayan ama tespit edilen conjunction'lar da göster (daha küçük)
    for sat_name, conjs in state["conjunctions"].items():
        for c in conjs:
            if c not in warnings and c.get("sat_position") is not None:
                if "ml_prediction" in c:
                    traces.append(create_conjunction_marker(
                        c["sat_position"], sat_name, c["debris_id"], c["min_distance_km"]
                    ))

fig = build_globe_figure(earth, traces)
st.plotly_chart(fig, use_container_width=True)

# İstatistikler
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Gösterilen Uydular", len(current_positions))
with col2:
    st.metric("Çöp Parçaları", len(debris_positions) if show_debris else 0)
with col3:
    st.metric("ML Uyarıları", len(warnings))
with col4:
    st.metric("Yörünge Çözünürlüğü", f"{orbit_duration} dk")
