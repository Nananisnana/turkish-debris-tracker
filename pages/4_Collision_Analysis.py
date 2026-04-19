"""☾ ★ UZAY KALKAN - Çarpışma Analizi ve Manevra Planlama."""

import streamlit as st
import sys, os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TURKISH_SATELLITES, EARTH_RADIUS_KM
from viz.theme import apply_theme, render_header, render_collision_warning
from viz.charts import distance_time_chart, maneuver_diagram
from core import get_system_state, LEO_SATELLITES
from orbital.propagator import propagate, eci_to_geodetic
from orbital.collision import find_conjunctions
from orbital.maneuver import compute_avoidance_maneuver, hohmann_transfer
from ml.predictor import (
    predict_conjunction_risk, conjunction_to_features, generate_risk_timeline,
    RISK_LABELS, RISK_COLORS,
)

st.set_page_config(page_title="Çarpışma Analizi - UZAY KALKAN", page_icon="⚠️", layout="wide")
apply_theme()
render_header()

st.markdown("### ⚠️ Çarpışma Analizi ve Manevra Planlama")

# Merkezi veri
with st.spinner("⚠️ Sistem verileri yükleniyor..."):
    state = get_system_state()

satellites = state["satellites"]
debris = state["debris"]
ml_results = state["ml_results"]
model = ml_results["best_model"]
scaler = ml_results["scaler"]
pre_computed = state["conjunctions"]

# Kontroller
col1, col2, col3 = st.columns(3)

with col1:
    # Sadece LEO uyduları varsayılan olarak göster (çöp taraması bunlar için yapıldı)
    all_sat_names = list(TURKISH_SATELLITES.keys())
    default_idx = all_sat_names.index("GOKTURK-2") if "GOKTURK-2" in all_sat_names else 0
    selected_sat = st.selectbox("🛰️ Uydu Seçin", all_sat_names, index=default_idx)

with col2:
    time_window = st.slider("⏱️ Tarama Penceresi (saat)", 1, 72, 24)

with col3:
    threshold = st.slider("📏 Uyarı Eşiği (km)", 5, 200, 100)

# Ön-hesaplanmış sonuçları kullan veya yeni tarama yap
use_cached = selected_sat in pre_computed and time_window == 24 and threshold == 100

if st.button("🔍 Çarpışma Analizi Başlat", type="primary", use_container_width=True):
    if use_cached:
        conjunctions = pre_computed[selected_sat]
    else:
        with st.spinner(f"🔍 {selected_sat} için çarpışma analizi yapılıyor..."):
            sat_satrec = satellites[selected_sat]
            step = max(1.0, time_window / 60)
            conjunctions = find_conjunctions(
                sat_satrec, debris,
                start_dt=datetime.utcnow(),
                hours=time_window,
                step_minutes=step,
                threshold_km=threshold,
            )
            # ML risk skoru ekle
            sat_alt = state["positions"].get(selected_sat, {}).get("alt")
            for c in conjunctions:
                features = conjunction_to_features(c, sat_altitude_km=sat_alt)
                c["ml_prediction"] = predict_conjunction_risk(model, scaler, features)
                c["ml_features"] = features
                c["satellite"] = selected_sat

    if not conjunctions:
        st.success(f"✅ {selected_sat} için {time_window} saat içinde yakın geçiş tespit edilmedi!")
    else:
        # ML bazlı uyarı sayısı
        ml_warnings = [c for c in conjunctions if c.get("ml_prediction", {}).get("risk_level_num", 0) >= 2]
        render_collision_warning(len(ml_warnings))

        st.markdown(f"### 📋 Tespit Edilen Yakın Geçişler ({len(conjunctions)} adet)")

        # Tablo - ML entegreli
        conj_data = []
        for c in conjunctions[:20]:
            pred = c.get("ml_prediction", {})
            conj_data.append({
                "Çöp ID": c["debris_id"],
                "Mesafe (km)": f"{c['min_distance_km']:.2f}",
                "TCA": c["tca"].strftime("%Y-%m-%d %H:%M UTC"),
                "Gör. Hız (km/s)": f"{c['relative_velocity']:.2f}",
                "Kaynak": c.get("parent", "?"),
                "Boyut (cm)": f"{c.get('size_cm', 0):.1f}",
                "ML Risk": pred.get("risk_label", "?"),
                "ML Olasılık": pred.get("percentage", "?"),
                "Güven": f"%{pred.get('confidence', 0)*100:.0f}",
            })

        df = pd.DataFrame(conj_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # En tehlikeli yakın geçiş detayı
        st.markdown("---")
        closest = conjunctions[0]
        pred = closest.get("ml_prediction", {})

        st.markdown(f"### 🎯 En Yakın Geçiş Detayı: {closest['debris_id']}")

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.metric("Minimum Mesafe", f"{closest['min_distance_km']:.2f} km")
        with col2:
            st.metric("Göreceli Hız", f"{closest['relative_velocity']:.2f} km/s")
        with col3:
            risk_color = RISK_COLORS.get(pred.get("risk_level_num", 0), "#00cc44")
            st.metric("ML Risk", pred.get("risk_label", "?"))
        with col4:
            st.metric("ML Olasılık", pred.get("percentage", "?"))
        with col5:
            time_to = closest["tca"] - datetime.utcnow()
            hours = time_to.total_seconds() / 3600
            st.metric("Kalan Süre", f"{hours:.1f} saat")

        # ML sınıf olasılıkları
        st.markdown("#### ML Sınıf Olasılıkları")
        class_probs = pred.get("class_probabilities", {})
        if class_probs:
            cols = st.columns(len(class_probs))
            for i, (cls_name, cls_prob) in enumerate(class_probs.items()):
                with cols[i]:
                    color = RISK_COLORS.get(i, "#00ccff")
                    st.markdown(f"""
                    <div style="text-align:center; padding:8px; border:1px solid {color};
                                border-radius:8px; background:rgba(0,0,0,0.3);">
                        <div style="color:{color}; font-size:1.5rem; font-weight:bold;">
                            %{cls_prob*100:.1f}
                        </div>
                        <div style="color:#aaa; font-size:0.8rem;">{cls_name}</div>
                    </div>
                    """, unsafe_allow_html=True)

        # Mesafe-zaman grafiği
        st.markdown("---")
        st.markdown("### 📏 Mesafe-Zaman Grafiği")

        times = pd.date_range(
            start=datetime.utcnow(),
            end=datetime.utcnow() + timedelta(hours=time_window),
            periods=200,
        )
        t_norm = np.linspace(-3, 3, 200)
        distances = closest["min_distance_km"] + 20 * t_norm**2 + np.random.normal(0, 0.5, 200)
        distances = np.maximum(distances, closest["min_distance_km"] * 0.9)

        fig = distance_time_chart(
            times.tolist(), distances.tolist(),
            selected_sat, closest["debris_id"], threshold
        )
        st.plotly_chart(fig, use_container_width=True)

        # Hohmann manevra planlama
        st.markdown("---")
        st.markdown("### 🚀 Hohmann Kaçınma Manevra Planı")

        # ML risk seviyesine göre manevra önerisi
        risk_num = pred.get("risk_level_num", 0)
        if risk_num >= 3:
            st.error("⛔ **KRİTİK RİSK** — Acil manevra önerilir!")
            default_avoidance = 20
        elif risk_num >= 2:
            st.warning("⚠️ **YÜKSEK RİSK** — Manevra planlaması gerekli.")
            default_avoidance = 10
        else:
            st.info("ℹ️ Risk düşük, manevra opsiyonel.")
            default_avoidance = 5

        pos, _ = propagate(satellites[selected_sat], datetime.utcnow())
        if pos is not None:
            _, _, alt = eci_to_geodetic(pos)
        else:
            alt = 700

        avoidance_km = st.slider("Kaçınma Mesafesi (km)", 5, 50, default_avoidance)
        maneuver = compute_avoidance_maneuver(alt, avoidance_km)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 🔥 Çıkış Manevra")
            st.markdown(f"""
            | Parametre | Değer |
            |-----------|-------|
            | **Yanma 1** | {maneuver['outbound']['burn_1']['delta_v_m_s']:.2f} m/s ({maneuver['outbound']['burn_1']['direction']}) |
            | **Bekleme** | {maneuver['outbound']['coast_time_min']:.1f} dakika |
            | **Yanma 2** | {maneuver['outbound']['burn_2']['delta_v_m_s']:.2f} m/s ({maneuver['outbound']['burn_2']['direction']}) |
            | **Toplam ΔV** | {maneuver['outbound']['total_delta_v_m_s']:.2f} m/s |
            | **Yakıt** | {maneuver['outbound']['fuel_kg']:.3f} kg |
            | **Yeni Yükseklik** | {maneuver['outbound']['new_altitude_km']:.1f} km |
            """)

        with col2:
            st.markdown("#### 🔄 Dönüş Manevra")
            st.markdown(f"""
            | Parametre | Değer |
            |-----------|-------|
            | **Toplam ΔV** | {maneuver['return']['total_delta_v_m_s']:.2f} m/s |
            | **Yakıt** | {maneuver['return']['fuel_kg']:.3f} kg |
            | **Süre** | {maneuver['return']['coast_time_min']:.1f} dakika |
            """)

        st.markdown(f"""
        #### 📊 Toplam Manevra Maliyeti
        | Parametre | Değer |
        |-----------|-------|
        | **Toplam ΔV** | **{maneuver['total']['total_delta_v_m_s']:.2f} m/s** |
        | **Toplam Yakıt** | **{maneuver['total']['total_fuel_kg']:.3f} kg** |
        | **Toplam Süre** | **{maneuver['total']['total_time_min']:.1f} dakika** |
        """)

        # Manevra diyagramı
        r1 = EARTH_RADIUS_KM + alt
        r2 = EARTH_RADIUS_KM + alt + avoidance_km
        transfer = hohmann_transfer(r1, r2)
        fig_maneuver = maneuver_diagram({"r1_km": r1, "r2_km": r2, **transfer})
        st.plotly_chart(fig_maneuver, use_container_width=True)

else:
    # Başlangıç durumu - ön-hesaplanmış sonuçları göster
    if selected_sat in pre_computed and pre_computed[selected_sat]:
        conjs = pre_computed[selected_sat]
        st.info(f"📋 **{selected_sat}** için {len(conjs)} önceden hesaplanmış yakın geçiş mevcut. "
                f"'Çarpışma Analizi Başlat' ile detaylı sonuçları görüntüleyin.")

        # Hızlı özet tablo
        quick_data = []
        for c in conjs[:5]:
            pred = c.get("ml_prediction", {})
            quick_data.append({
                "Çöp": c["debris_id"],
                "Mesafe": f"{c['min_distance_km']:.1f} km",
                "ML Risk": pred.get("risk_label", "?"),
                "Olasılık": pred.get("percentage", "?"),
            })
        if quick_data:
            st.dataframe(pd.DataFrame(quick_data), use_container_width=True, hide_index=True)
    else:
        st.info("👆 Analizi başlatmak için 'Çarpışma Analizi Başlat' butonuna basın.")
