"""☾ ★ UZAY KALKAN - Görüntü İşleme ile Çöp Tespiti."""

import streamlit as st
import sys, os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viz.theme import apply_theme, render_header
from vision.starfield import generate_starfield, add_debris_to_frame, generate_frame_sequence
from vision.detector import detect_debris_frame_diff, detect_with_blob_detector

st.set_page_config(page_title="Görüntü Tespiti - UZAY KALKAN", page_icon="🔭", layout="wide")
apply_theme()
render_header()

st.markdown("### 🔭 Yerden Gözlem - Uzay Çöpü Tespiti")
st.markdown("""
Sentetik teleskop görüntüleri üzerinde frame farkı yöntemi ile hareketli uzay çöpü
parçalarını tespit eder. Gerçek gözlem sistemlerinde kullanılan temel yöntemi simüle eder.
""")

# Kontroller
with st.sidebar:
    st.markdown("### 🎛️ Tespit Parametreleri")
    num_debris = st.slider("Çöp Parçası Sayısı", 3, 15, 6)
    num_stars = st.slider("Yıldız Sayısı", 500, 3000, 1500)
    sensitivity = st.slider("Tespit Hassasiyeti", 5, 30, 15)
    seed = st.number_input("Random Seed", value=42, min_value=0, max_value=999)

# Frame üretimi
st.markdown("---")
st.markdown("### 📸 Teleskop Görüntü Sekansı")

if st.button("🔭 Gözlem Başlat", type="primary", use_container_width=True):
    with st.spinner("Teleskop görüntüleri üretiliyor..."):
        # Frame'leri üret
        base = generate_starfield(width=800, height=600, num_stars=num_stars, seed=seed)
        frame1, _ = add_debris_to_frame(base, frame_idx=0, num_debris=num_debris, seed=seed)
        frame2, true_positions = add_debris_to_frame(base, frame_idx=1, num_debris=num_debris, seed=seed)
        frame3, _ = add_debris_to_frame(base, frame_idx=2, num_debris=num_debris, seed=seed)

    # Ham görüntüler
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Frame 1** (t=0s)")
        st.image(frame1, caption="Ham teleskop görüntüsü", use_container_width=True)
    with col2:
        st.markdown("**Frame 2** (t=1s)")
        st.image(frame2, caption="Ham teleskop görüntüsü", use_container_width=True)
    with col3:
        st.markdown("**Frame 3** (t=2s)")
        st.image(frame3, caption="Ham teleskop görüntüsü", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🎯 Tespit Sonuçları")

    with st.spinner("Frame farkı analizi yapılıyor..."):
        # Frame farkı ile tespit
        result_12 = detect_debris_frame_diff(frame1, frame2, min_area=sensitivity//2)
        result_23 = detect_debris_frame_diff(frame2, frame3, min_area=sensitivity//2)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Frame 1→2 Tespit**")
        # BGR to RGB dönüşümü
        annotated_rgb = cv2.cvtColor(result_12["annotated_image"], cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption=f"Tespit edilen: {result_12['count']} nesne",
                 use_container_width=True)

    with col2:
        st.markdown("**Frame 2→3 Tespit**")
        annotated_rgb = cv2.cvtColor(result_23["annotated_image"], cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, caption=f"Tespit edilen: {result_23['count']} nesne",
                 use_container_width=True)

    # Fark görüntüleri
    st.markdown("---")
    st.markdown("### 🔬 Frame Farkı Görüntüleri")

    col1, col2 = st.columns(2)
    with col1:
        st.image(result_12["diff_image"], caption="Frame 1→2 Farkı (eşikleme sonrası)",
                 use_container_width=True)
    with col2:
        st.image(result_23["diff_image"], caption="Frame 2→3 Farkı (eşikleme sonrası)",
                 use_container_width=True)

    # İstatistikler
    st.markdown("---")
    st.markdown("### 📊 Tespit İstatistikleri")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Gerçek Çöp Sayısı", num_debris)
    with col2:
        avg_detected = (result_12["count"] + result_23["count"]) / 2
        st.metric("Ort. Tespit Edilen", f"{avg_detected:.0f}")
    with col3:
        detection_rate = min(avg_detected / max(num_debris, 1) * 100, 100)
        st.metric("Tespit Oranı", f"%{detection_rate:.0f}")
    with col4:
        st.metric("Hassasiyet Eşiği", f"{sensitivity} px")

    # Tespit detayları tablosu
    if result_12["detections"]:
        st.markdown("#### 📋 Tespit Edilen Nesneler (Frame 1→2)")
        import pandas as pd
        det_data = []
        for i, (x, y, w, h, area) in enumerate(result_12["detections"]):
            det_data.append({
                "ID": f"OBJ-{i+1:03d}",
                "X": x, "Y": y,
                "Genişlik": w, "Yükseklik": h,
                "Alan (px)": f"{area:.0f}",
                "Durum": "🔴 Hareketli Nesne",
            })
        st.dataframe(pd.DataFrame(det_data), use_container_width=True, hide_index=True)

else:
    # Başlangıç durumu - örnek görüntü göster
    st.info("👆 'Gözlem Başlat' butonuna basarak teleskop simülasyonunu başlatın.")

    # Statik önizleme
    preview = generate_starfield(width=800, height=400, num_stars=1000, seed=42)
    st.image(preview, caption="Örnek yıldız alanı (gözlem öncesi)", use_container_width=True)
