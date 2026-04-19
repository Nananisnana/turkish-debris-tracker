"""☾ ★ UZAY KALKAN - Merkezi Veri ve ML Pipeline.

Tüm sayfalar bu modülü kullanarak paylaşılan veriye erişir.
Veri bir kez yüklenir, ML bir kez eğitilir, her sayfa cache'den alır.
"""

import streamlit as st
import numpy as np
from datetime import datetime, timedelta

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import TURKISH_SATELLITES
from data.tle_loader import load_all_satellites
from data.debris_generator import generate_debris
from orbital.propagator import propagate, eci_to_geodetic, get_orbital_period
from orbital.collision import find_conjunctions
from ml.predictor import (
    train_all_models, predict_conjunction_risk, conjunction_to_features,
    generate_training_data, RISK_LABELS, RISK_COLORS,
)

# Sadece LEO uyduları için çöp taraması yap (GEO'da çöp riski çok düşük)
LEO_SATELLITES = [
    name for name, info in TURKISH_SATELLITES.items()
    if info["orbit"] == "LEO"
]


@st.cache_resource(ttl=600, show_spinner=False)
def get_system_state():
    """Tüm sistem verisini yükle, ML eğit, conjunction analizi yap.

    Bu fonksiyon bir kez çalışır, sonuç 10 dakika cache'lenir.
    Tüm sayfalar bu fonksiyonun çıktısını kullanır.

    Returns:
        dict: satellites, debris, positions, conjunctions, ml_results, warnings
    """
    # 1. Uyduları yükle
    satellites = load_all_satellites()

    # 2. Sentetik çöp üret
    debris = generate_debris(satellites, num_debris=500)

    # 3. Mevcut pozisyonları hesapla
    now = datetime.utcnow()
    positions = {}
    for name, sat in satellites.items():
        pos, vel = propagate(sat, now)
        if pos is not None:
            lat, lon, alt = eci_to_geodetic(pos)
            positions[name] = {
                "lat": lat, "lon": lon, "alt": alt,
                "pos_eci": pos, "vel_eci": vel,
                "speed_km_s": np.linalg.norm(vel),
                "period_min": get_orbital_period(sat),
            }

    # 4. ML model eğit
    df = generate_training_data(n_samples=3000)
    ml_results = train_all_models(df)

    # 5. Conjunction analizi (sadece LEO uyduları - hız için)
    # Tarama için çöp alt kümesi (hız optimizasyonu)
    debris_subset = dict(list(debris.items())[:150])

    all_conjunctions = {}
    for name in LEO_SATELLITES:
        if name not in satellites:
            continue
        conjs = find_conjunctions(
            satellites[name], debris_subset,
            start_dt=now,
            hours=12,
            step_minutes=5.0,
            threshold_km=100,
        )
        all_conjunctions[name] = conjs

    # 6. Her conjunction'a ML risk skoru ekle
    model = ml_results["best_model"]
    scaler = ml_results["scaler"]

    all_warnings = []
    for sat_name, conjs in all_conjunctions.items():
        sat_alt = positions.get(sat_name, {}).get("alt")
        for c in conjs:
            features = conjunction_to_features(c, sat_altitude_km=sat_alt)
            c["ml_prediction"] = predict_conjunction_risk(model, scaler, features)
            c["ml_features"] = features
            c["satellite"] = sat_name

            if c["ml_prediction"]["risk_level_num"] >= 2:
                all_warnings.append(c)

    # Uyarıları risk skoruna göre sırala (en tehlikeli önce)
    all_warnings.sort(key=lambda w: w["ml_prediction"]["probability"], reverse=True)

    # En yakın geçiş mesafesini bul
    all_conjs_flat = [c for conjs in all_conjunctions.values() for c in conjs]
    closest_distance = min((c["min_distance_km"] for c in all_conjs_flat), default=999)

    return {
        "satellites": satellites,
        "debris": debris,
        "positions": positions,
        "conjunctions": all_conjunctions,
        "all_conjunctions_flat": all_conjs_flat,
        "ml_results": ml_results,
        "ml_training_df": df,
        "warnings": all_warnings,
        "stats": {
            "num_satellites": len(satellites),
            "num_debris": len(debris),
            "num_warnings": len(all_warnings),
            "closest_distance_km": closest_distance,
            "num_conjunctions": len(all_conjs_flat),
            "timestamp": now,
        },
    }
