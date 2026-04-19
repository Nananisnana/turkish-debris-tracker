"""☾ ★ UZAY KALKAN - ML Model Detayları."""

import streamlit as st
import sys, os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import BG_DARK, RED, WHITE
from viz.theme import apply_theme, render_header
from core import get_system_state
from ml.predictor import (
    predict_conjunction_risk, generate_risk_timeline, compute_shap_values,
    FEATURES, FEATURE_NAMES_TR, RISK_LABELS, RISK_COLORS,
)

st.set_page_config(page_title="Model Detayları - UZAY KALKAN", page_icon="🤖", layout="wide")
apply_theme()
render_header()

st.markdown("### 🤖 ML Model Detayları ve Açıklanabilirlik")
st.markdown("""
Bu model **tüm sistemde** kullanılmaktadır — Dashboard uyarıları, Collision Analysis risk
tahminleri ve 3D Globe renklendirmeleri bu modelden beslenir.
""")

# Merkezi veri (model zaten eğitilmiş)
with st.spinner("📊 Model verileri yükleniyor..."):
    state = get_system_state()

results = state["ml_results"]
df = state["ml_training_df"]

mr = results["model_results"]
best_name = results["best_model_name"]

# =====================================================================
# TAB YAPISI
# =====================================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Model Karşılaştırma",
    "🔑 Feature Analizi",
    "🎯 Canlı Tahmin",
    "📈 Zaman Serisi Risk",
    "🔬 SHAP Açıklanabilirlik",
])

# =====================================================================
# TAB 1: MODEL KARŞILAŞTIRMA
# =====================================================================
with tab1:
    st.markdown("### 📊 Model Karşılaştırma Tablosu")

    # Karşılaştırma tablosu
    comp_data = []
    for name, r in mr.items():
        comp_data.append({
            "Model": name,
            "Multi-Class Acc": f"%{r['accuracy_multi']*100:.1f}",
            "Binary Acc": f"%{r['accuracy_binary']*100:.1f}",
            "F1 Score": f"{r['f1_binary']:.3f}",
            "AUC-ROC": f"{r['roc']['auc']:.3f}",
            "PR-AUC": f"{r['pr']['auc']:.3f}",
            "CV Mean": f"%{r['cv_mean']*100:.1f}",
            "En İyi": "⭐" if name == best_name else "",
        })

    df_comp = pd.DataFrame(comp_data)
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    # KPI'lar - en iyi model
    best = mr[best_name]
    st.markdown(f"### 🏆 En İyi Model: **{best_name}**")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Multi-Class Acc", f"%{best['accuracy_multi']*100:.1f}")
    with col2:
        st.metric("Binary Acc", f"%{best['accuracy_binary']*100:.1f}")
    with col3:
        st.metric("F1 Score", f"{best['f1_binary']:.3f}")
    with col4:
        st.metric("AUC-ROC", f"{best['roc']['auc']:.3f}")
    with col5:
        st.metric("PR-AUC", f"{best['pr']['auc']:.3f}")

    st.markdown("---")

    # ROC ve PR eğrileri yan yana
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 ROC Eğrileri")
        fig_roc = go.Figure()
        colors = ['#00ccff', '#ff6600', '#00ff66', '#cc66ff', '#ffcc00']
        for i, (name, r) in enumerate(mr.items()):
            fig_roc.add_trace(go.Scatter(
                x=r["roc"]["fpr"], y=r["roc"]["tpr"],
                mode='lines', name=f'{name} (AUC={r["roc"]["auc"]:.3f})',
                line=dict(color=colors[i % len(colors)], width=2),
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines', name='Rastgele',
            line=dict(color='#444', dash='dash'),
        ))
        fig_roc.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
            font=dict(color=WHITE), height=400,
            xaxis=dict(title="FPR", gridcolor='#1a1a5e'),
            yaxis=dict(title="TPR", gridcolor='#1a1a5e'),
            legend=dict(bgcolor='rgba(10,10,46,0.8)', font=dict(size=9)),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col2:
        st.markdown("### 📉 Precision-Recall Eğrileri")
        fig_pr = go.Figure()
        for i, (name, r) in enumerate(mr.items()):
            fig_pr.add_trace(go.Scatter(
                x=r["pr"]["recall"], y=r["pr"]["precision"],
                mode='lines', name=f'{name} (AUC={r["pr"]["auc"]:.3f})',
                line=dict(color=colors[i % len(colors)], width=2),
            ))
        fig_pr.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
            font=dict(color=WHITE), height=400,
            xaxis=dict(title="Recall", gridcolor='#1a1a5e'),
            yaxis=dict(title="Precision", gridcolor='#1a1a5e'),
            legend=dict(bgcolor='rgba(10,10,46,0.8)', font=dict(size=9)),
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Confusion Matrix (multi-class)
    st.markdown("### 🔢 Multi-Class Confusion Matrix (En İyi Model)")
    cm = best["confusion_matrix_multi"]
    labels = [RISK_LABELS[i] for i in range(4)]

    fig_cm = go.Figure(data=go.Heatmap(
        z=cm, x=[f"{l} (Tahmin)" for l in labels], y=[f"{l} (Gerçek)" for l in labels],
        colorscale=[[0, '#0d0d35'], [0.3, '#00ccff'], [0.6, '#ffaa00'], [1, RED]],
        text=cm, texttemplate="%{text}", textfont=dict(size=16, color='white'),
        showscale=False,
    ))
    fig_cm.update_layout(
        paper_bgcolor=BG_DARK, plot_bgcolor=BG_DARK,
        font=dict(color=WHITE), height=400,
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    # Radar chart - model karşılaştırma
    st.markdown("### 🕸️ Model Radar Karşılaştırma")
    categories = ["Accuracy", "F1", "AUC-ROC", "PR-AUC", "CV Score"]
    fig_radar = go.Figure()

    for i, (name, r) in enumerate(mr.items()):
        values = [
            r["accuracy_multi"], r["f1_binary"],
            r["roc"]["auc"], r["pr"]["auc"], r["cv_mean"],
        ]
        values.append(values[0])  # close the polygon
        cats = categories + [categories[0]]

        fig_radar.add_trace(go.Scatterpolar(
            r=values, theta=cats, name=name,
            line=dict(color=colors[i % len(colors)]),
            fill='toself', opacity=0.15,
        ))

    fig_radar.update_layout(
        polar=dict(
            bgcolor='#0d0d35',
            radialaxis=dict(visible=True, range=[0.5, 1], gridcolor='#1a1a5e', color='white'),
            angularaxis=dict(gridcolor='#1a1a5e', color='white'),
        ),
        paper_bgcolor=BG_DARK, font=dict(color=WHITE), height=450,
        legend=dict(bgcolor='rgba(10,10,46,0.8)'),
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# =====================================================================
# TAB 2: FEATURE ANALİZİ
# =====================================================================
with tab2:
    st.markdown("### 🔑 Feature Importance (Özellik Önem Sırası)")

    # Her tree-based model için feature importance
    fi_models = {n: r for n, r in mr.items() if "feature_importance" in r}

    if fi_models:
        selected_fi_model = st.selectbox(
            "Model Seçin", list(fi_models.keys()),
            index=list(fi_models.keys()).index("XGBoost") if "XGBoost" in fi_models else 0,
        )
        importance = fi_models[selected_fi_model]["feature_importance"]

        names = [FEATURE_NAMES_TR.get(k, k) for k in importance.keys()]
        values = list(importance.values())

        fig_imp = go.Figure(data=[go.Bar(
            x=values, y=names, orientation='h',
            marker_color=[RED if v > 0.1 else '#ffaa00' if v > 0.05 else '#00ccff' for v in values],
            text=[f"{v:.3f}" for v in values], textposition='outside',
        )])
        fig_imp.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
            font=dict(color=WHITE), height=600,
            xaxis=dict(title="Önem Skoru", gridcolor='#1a1a5e'),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=200),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # Feature dağılım analizi
    st.markdown("---")
    st.markdown("### 📊 Feature Dağılımları (Risk Seviyesine Göre)")

    top_features = list(fi_models[selected_fi_model]["feature_importance"].keys())[:4]
    fig_dist = make_subplots(rows=2, cols=2, subplot_titles=[
        FEATURE_NAMES_TR.get(f, f) for f in top_features
    ])

    for idx, feat in enumerate(top_features):
        row, col = idx // 2 + 1, idx % 2 + 1
        for risk_lvl in range(4):
            subset = df[df["risk_level"] == risk_lvl][feat]
            fig_dist.add_trace(go.Histogram(
                x=subset, name=f"{RISK_LABELS[risk_lvl]}",
                marker_color=RISK_COLORS[risk_lvl], opacity=0.6,
                showlegend=(idx == 0),
                nbinsx=30,
            ), row=row, col=col)

    fig_dist.update_layout(
        paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
        font=dict(color=WHITE), height=600, barmode='overlay',
        legend=dict(bgcolor='rgba(10,10,46,0.8)'),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    # Correlation matrix (üst 10 feature)
    st.markdown("---")
    st.markdown("### 🔗 Feature Korelasyon Matrisi")

    top10 = list(fi_models[selected_fi_model]["feature_importance"].keys())[:10]
    corr = df[top10].corr()
    labels_tr = [FEATURE_NAMES_TR.get(f, f)[:15] for f in top10]

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values, x=labels_tr, y=labels_tr,
        colorscale=[[0, '#0d3d7a'], [0.5, '#0d0d35'], [1, RED]],
        text=np.round(corr.values, 2), texttemplate="%{text}",
        textfont=dict(size=9, color='white'),
        zmid=0,
    ))
    fig_corr.update_layout(
        paper_bgcolor=BG_DARK, plot_bgcolor=BG_DARK,
        font=dict(color=WHITE), height=500,
    )
    st.plotly_chart(fig_corr, use_container_width=True)


# =====================================================================
# TAB 3: CANLI TAHMİN
# =====================================================================
with tab3:
    st.markdown("### 🎯 Canlı Çarpışma Risk Tahmini")
    st.markdown("Parametreleri ayarlayarak anlık 4 seviyeli risk tahmini yapın:")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Ham Yörünge Parametreleri**")
        pred_distance = st.number_input("Min Mesafe (km)", 0.01, 200.0, 5.0, 0.5)
        pred_velocity = st.number_input("Göreceli Hız (km/s)", 0.01, 15.0, 7.5, 0.5)
        pred_sat_alt = st.number_input("Uydu Yüksekliği (km)", 200, 40000, 600)
        pred_deb_alt = st.number_input("Çöp Yüksekliği (km)", 200, 40000, 620)

    with col2:
        st.markdown("**Yörünge Elementleri**")
        pred_inc_diff = st.number_input("Eğim Farkı (°)", 0.0, 180.0, 2.0, 0.5)
        pred_ecc = st.number_input("Eksantriklik", 0.0, 0.5, 0.01, 0.005)
        pred_raan = st.number_input("RAAN Farkı (°)", 0.0, 180.0, 10.0, 1.0)
        pred_time = st.number_input("TCA'ya Süre (saat)", 0.1, 168.0, 4.0, 0.5)

    with col3:
        st.markdown("**Ek Parametreler**")
        pred_size = st.number_input("Çöp Boyutu (cm)", 0.5, 100.0, 10.0, 1.0)
        pred_angle = st.number_input("Yaklaşma Açısı (°)", 0.0, 180.0, 45.0, 5.0)
        pred_uncert = st.number_input("Pozisyon Belirsizliği (km)", 0.01, 10.0, 0.5, 0.1)

    # Türetilmiş feature'ları hesapla
    mu = 398600.4418
    alt_diff = abs(pred_sat_alt - pred_deb_alt)
    closing_spd = abs(pred_velocity * np.cos(np.radians(pred_angle / 2)))
    energy_log = np.log1p(pred_size**2 * pred_velocity**2)
    r_sat = 6371 + pred_sat_alt
    r_deb = 6371 + pred_deb_alt
    orb_e_diff = abs(-mu / (2 * r_sat) - (-mu / (2 * r_deb)))
    miss_rate = pred_distance / (pred_velocity + 0.01)
    is_leo = pred_sat_alt < 2000
    congestion = (1.5 if is_leo else 0.3) * np.exp(-alt_diff / 200)
    time_risk = 1.0 / (1.0 + pred_time / 6)

    prediction_data = {
        "min_distance_km": pred_distance,
        "relative_velocity_km_s": pred_velocity,
        "sat_altitude_km": pred_sat_alt,
        "debris_altitude_km": pred_deb_alt,
        "inclination_diff_deg": pred_inc_diff,
        "eccentricity_debris": pred_ecc,
        "raan_diff_deg": pred_raan,
        "time_to_tca_hours": pred_time,
        "debris_size_cm": pred_size,
        "approach_angle_deg": pred_angle,
        "position_uncertainty_km": pred_uncert,
        "altitude_diff_km": alt_diff,
        "closing_speed_km_s": closing_spd,
        "collision_energy_log": energy_log,
        "orbital_energy_diff": orb_e_diff,
        "miss_distance_rate": miss_rate,
        "congestion_factor": congestion,
        "time_risk_factor": time_risk,
    }

    prediction = predict_conjunction_risk(
        results["best_model"], results["scaler"], prediction_data
    )

    st.markdown("---")

    # Sonuç gösterimi
    prob = prediction["probability"]
    risk_num = prediction["risk_level_num"]
    color = RISK_COLORS.get(risk_num, "#00cc44")
    label = prediction["risk_label"]

    col1, col2 = st.columns([1, 1])

    with col1:
        # Büyük risk göstergesi
        st.markdown(f"""
        <div style="text-align:center; padding:30px; background:{BG_DARK};
                    border:3px solid {color}; border-radius:16px;">
            <h1 style="color:{color}; font-size:4rem; margin:0;">%{prob*100:.1f}</h1>
            <h2 style="color:{color}; margin:10px 0;">{label}</h2>
            <p style="color:#aaaacc;">Yüksek Risk Olasılığı (Sınıf ≥ 2)</p>
        </div>
        """, unsafe_allow_html=True)

        # Sınıf olasılıkları
        st.markdown("#### Sınıf Olasılıkları")
        class_probs = prediction["class_probabilities"]
        for cls_name, cls_prob in class_probs.items():
            cls_color = RISK_COLORS.get(
                list(RISK_LABELS.values()).index(cls_name) if cls_name in RISK_LABELS.values() else 0,
                "#00ccff"
            )
            bar_width = cls_prob * 100
            st.markdown(f"""
            <div style="margin:4px 0;">
                <span style="color:white; width:70px; display:inline-block;">{cls_name}</span>
                <div style="display:inline-block; background:#1a1a5e; width:60%; height:20px;
                            border-radius:4px; vertical-align:middle;">
                    <div style="background:{cls_color}; width:{bar_width}%; height:100%;
                                border-radius:4px;"></div>
                </div>
                <span style="color:white; margin-left:8px;">%{cls_prob*100:.1f}</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob * 100,
            title=dict(text="Çarpışma Risk Skoru", font=dict(color='white', size=16)),
            number=dict(suffix="%", font=dict(color='white', size=40)),
            delta=dict(reference=30, increasing=dict(color=RED), decreasing=dict(color="#00cc44")),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor='white', tickfont=dict(color='white')),
                bar=dict(color=color),
                bgcolor='#0d0d35',
                steps=[
                    dict(range=[0, 20], color='#002211'),
                    dict(range=[20, 45], color='#112200'),
                    dict(range=[45, 75], color='#332200'),
                    dict(range=[75, 100], color='#330000'),
                ],
                threshold=dict(line=dict(color="white", width=3), thickness=0.8, value=prob*100),
            ),
        ))
        fig_gauge.update_layout(
            paper_bgcolor=BG_DARK, font=dict(color='white'), height=300,
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        st.metric("Model Güven Skoru", f"%{prediction['confidence']*100:.1f}")


# =====================================================================
# TAB 4: ZAMAN SERİSİ RİSK
# =====================================================================
with tab4:
    st.markdown("### 📈 Zaman Serisi Risk Tahmini")
    st.markdown("Yakın geçiş senaryosunun zaman içindeki risk değişimi:")

    tl_hours = st.slider("Tahmin Penceresi (saat)", 6, 72, 24, key="tl_hours")

    base_conj = {
        "min_distance_km": 15.0,
        "relative_velocity_km_s": 8.0,
        "sat_altitude_km": 600,
        "debris_altitude_km": 610,
        "inclination_diff_deg": 2.0,
        "eccentricity_debris": 0.01,
        "raan_diff_deg": 5.0,
        "time_to_tca_hours": float(tl_hours),
        "debris_size_cm": 15.0,
        "approach_angle_deg": 30.0,
        "position_uncertainty_km": 0.5,
        "altitude_diff_km": 10.0,
        "closing_speed_km_s": 7.0,
        "collision_energy_log": np.log1p(15**2 * 8**2),
        "orbital_energy_diff": 0.5,
        "miss_distance_rate": 15.0 / 8.0,
        "congestion_factor": 1.2,
        "time_risk_factor": 1.0 / (1.0 + float(tl_hours) / 6),
    }

    with st.spinner("Zaman serisi hesaplanıyor..."):
        timeline = generate_risk_timeline(
            results["best_model"], results["scaler"],
            base_conj, hours=tl_hours, steps=80,
        )

    # Risk trendi grafiği
    fig_tl = go.Figure()

    # Risk skoru çizgisi
    fig_tl.add_trace(go.Scatter(
        x=timeline["times_hours"], y=[s * 100 for s in timeline["risk_scores"]],
        mode='lines+markers', name='Risk Skoru (%)',
        line=dict(color='#00ccff', width=2),
        marker=dict(size=3),
        fill='tozeroy', fillcolor='rgba(0,204,255,0.1)',
    ))

    # Eşik çizgileri
    fig_tl.add_hline(y=75, line_dash="dash", line_color=RED,
                     annotation_text="⛔ Kritik (%75)", annotation_position="top right")
    fig_tl.add_hline(y=45, line_dash="dot", line_color="#ffaa00",
                     annotation_text="⚠️ Yüksek (%45)", annotation_position="top right")
    fig_tl.add_hline(y=20, line_dash="dot", line_color="#88cc00",
                     annotation_text="Düşük (%20)", annotation_position="top right")

    fig_tl.update_layout(
        title="Risk Skoru Zaman Trendi",
        xaxis_title="Zaman (saat sonra)",
        yaxis_title="Risk Skoru (%)",
        paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
        font=dict(color=WHITE), height=450,
        xaxis=dict(gridcolor='#1a1a5e'),
        yaxis=dict(gridcolor='#1a1a5e', range=[0, 100]),
    )
    st.plotly_chart(fig_tl, use_container_width=True)

    # Risk seviyesi zaman çizelgesi (heatmap)
    st.markdown("#### Risk Seviyesi Zaman Çizelgesi")
    risk_colors_mapped = [RISK_COLORS[l] for l in timeline["risk_levels"]]

    fig_bar = go.Figure(data=go.Bar(
        x=timeline["times_hours"],
        y=[1] * len(timeline["times_hours"]),
        marker_color=risk_colors_mapped,
        hovertemplate='Saat: %{x:.1f}<br>Risk: %{text}<extra></extra>',
        text=[RISK_LABELS[l] for l in timeline["risk_levels"]],
    ))
    fig_bar.update_layout(
        paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
        font=dict(color=WHITE), height=120,
        xaxis=dict(title="Saat", gridcolor='#1a1a5e'),
        yaxis=dict(visible=False),
        margin=dict(t=10, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Risk değişim hızı
    risk_arr = np.array(timeline["risk_scores"])
    time_arr = np.array(timeline["times_hours"])
    if len(risk_arr) > 1:
        drdt = np.gradient(risk_arr, time_arr) * 100  # %/saat

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mevcut Risk", f"%{risk_arr[0]*100:.1f}")
        with col2:
            st.metric("Maksimum Risk", f"%{risk_arr.max()*100:.1f}")
        with col3:
            max_drdt = drdt[np.argmax(np.abs(drdt))]
            st.metric("Maks Risk Değişim Hızı", f"%{max_drdt:.2f}/saat")


# =====================================================================
# TAB 5: SHAP AÇIKLANABILIRLIK
# =====================================================================
with tab5:
    st.markdown("### 🔬 SHAP Açıklanabilirlik Analizi")

    # SHAP hesapla (sadece tree-based modeller için)
    shap_model_name = st.selectbox(
        "SHAP Analizi İçin Model",
        [n for n in mr if "feature_importance" in mr[n]],
        index=0,
    )
    shap_model = mr[shap_model_name]["model"]

    with st.spinner("SHAP değerleri hesaplanıyor..."):
        shap_result = compute_shap_values(shap_model, results["X_test"], max_samples=150)

    if shap_result is not None:
        shap_vals = shap_result["shap_values"]
        X_sub = shap_result["X_subset"]

        # SHAP multi-class ise, en yüksek risk sınıfını seç
        if isinstance(shap_vals, list):
            # Her sınıf için ayrı SHAP values
            shap_class = st.selectbox(
                "Risk Sınıfı", list(RISK_LABELS.values()),
                index=3,  # Kritik
            )
            class_idx = list(RISK_LABELS.values()).index(shap_class)
            sv = shap_vals[class_idx] if class_idx < len(shap_vals) else shap_vals[-1]
        else:
            sv = shap_vals

        # SHAP summary bar plot (manual plotly)
        st.markdown("#### 📊 SHAP Özellik Etki Sıralaması")

        mean_shap = np.abs(sv).mean(axis=0)
        sorted_idx = np.argsort(mean_shap)[::-1]

        feat_names = [FEATURE_NAMES_TR.get(FEATURES[i], FEATURES[i]) for i in sorted_idx]
        feat_vals = [mean_shap[i] for i in sorted_idx]

        fig_shap_bar = go.Figure(data=go.Bar(
            x=feat_vals, y=feat_names, orientation='h',
            marker_color=[RED if v > np.percentile(feat_vals, 75) else '#00ccff' for v in feat_vals],
            text=[f"{v:.4f}" for v in feat_vals], textposition='outside',
        ))
        fig_shap_bar.update_layout(
            title=f"SHAP Mean |Value| - {shap_class if isinstance(shap_vals, list) else 'Tüm Sınıflar'}",
            paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
            font=dict(color=WHITE), height=600,
            xaxis=dict(title="mean(|SHAP value|)", gridcolor='#1a1a5e'),
            yaxis=dict(autorange="reversed"),
            margin=dict(l=200),
        )
        st.plotly_chart(fig_shap_bar, use_container_width=True)

        # SHAP beeswarm (scatter) - manual plotly
        st.markdown("#### 🐝 SHAP Beeswarm Plot (Top 8 Feature)")

        top8_idx = sorted_idx[:8]
        fig_bee = make_subplots(rows=8, cols=1, shared_xaxes=True, vertical_spacing=0.02)

        for plot_i, feat_i in enumerate(top8_idx):
            feat_name = FEATURE_NAMES_TR.get(FEATURES[feat_i], FEATURES[feat_i])
            shap_v = sv[:, feat_i]
            feat_v = X_sub.iloc[:, feat_i].values

            # Normalize feature values for color
            fmin, fmax = feat_v.min(), feat_v.max()
            feat_norm = (feat_v - fmin) / (fmax - fmin + 1e-10)

            # Color: blue (low) to red (high)
            colors_rgb = [
                f'rgb({int(255*fn)}, {int(50*(1-fn))}, {int(255*(1-fn))})'
                for fn in feat_norm
            ]

            fig_bee.add_trace(go.Scatter(
                x=shap_v,
                y=np.random.normal(0, 0.15, len(shap_v)),
                mode='markers', name=feat_name,
                marker=dict(size=4, color=colors_rgb, opacity=0.7),
                showlegend=False,
                hovertemplate=f'{feat_name}<br>SHAP: %{{x:.4f}}<extra></extra>',
            ), row=plot_i + 1, col=1)

            fig_bee.update_yaxes(
                title_text=feat_name[:12], row=plot_i + 1, col=1,
                showticklabels=False, title_font=dict(size=9, color='white'),
            )

        fig_bee.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor='#0d0d35',
            font=dict(color=WHITE), height=700,
            xaxis8=dict(title="SHAP Value", gridcolor='#1a1a5e'),
        )
        for i in range(1, 9):
            fig_bee.update_xaxes(gridcolor='#1a1a5e', row=i, col=1)

        st.plotly_chart(fig_bee, use_container_width=True)

    else:
        st.warning("SHAP kütüphanesi yüklenemedi. `pip install shap` ile kurun.")

    # Veri seti özet istatistikleri
    st.markdown("---")
    st.markdown("### 📋 Veri Seti Özeti")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Toplam Örnek", len(df))
    with col2:
        st.metric("Feature Sayısı", len(FEATURES))
    with col3:
        st.metric("Risk Sınıfları", "4 seviye")
    with col4:
        st.metric("Modeller", f"{len(mr)} model")
