"""ML çarpışma olasılık tahmin modeli - 9/10 seviye.

Fizik tabanlı veri üretimi, feature engineering, multi-class risk,
model karşılaştırma (RF/GBM/XGB/LogReg), ensemble voting,
cross-validation, SHAP açıklanabilirlik, zaman serisi risk tahmini.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve, f1_score
)
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1) FİZİK TABANLI SENTETİK VERİ ÜRETİMİ
# ---------------------------------------------------------------------------

def _mahalanobis_collision_prob(miss_distance_km, combined_radius_km, position_sigma_km):
    """NASA Conjunction Assessment yaklaşımı ile çarpışma olasılığı.

    Basitleştirilmiş 2D encounter model (Alfano yöntemi).
    P = (r_combined^2) / (2 * sigma^2) * exp(-d^2 / (2 * sigma^2))
    """
    sigma2 = position_sigma_km ** 2
    r2 = combined_radius_km ** 2
    d2 = miss_distance_km ** 2
    prob = (r2 / (2 * sigma2)) * np.exp(-d2 / (2 * sigma2))
    return np.clip(prob, 0, 1)


def generate_training_data(n_samples=3000, seed=42):
    """Fizik tabanlı sentetik çarpışma eğitim verisi üret.

    NASA conjunction assessment metodolojisinden ilham alan
    gerçekçi yörünge parametreleri ve label üretimi.
    """
    rng = np.random.RandomState(seed)

    # --- Ham yörünge parametreleri (fiziksel olarak tutarlı) ---
    # LEO uyduları (200-2000 km) ve GEO uyduları (35000-36000 km) karışımı
    orbit_type = rng.choice(["LEO", "GEO"], n_samples, p=[0.65, 0.35])
    sat_altitude_km = np.where(
        orbit_type == "LEO",
        rng.uniform(300, 1200, n_samples),
        rng.uniform(35500, 36000, n_samples),
    )

    # Çöp yüksekliği - uyduya yakın (fiziksel olarak anlamlı çarpışma için)
    alt_offset = np.where(
        orbit_type == "LEO",
        rng.normal(0, 100, n_samples),       # LEO: +/- 100 km civarı
        rng.normal(0, 500, n_samples),        # GEO: +/- 500 km civarı
    )
    debris_altitude_km = sat_altitude_km + alt_offset
    debris_altitude_km = np.clip(debris_altitude_km, 200, 42000)

    # Minimum mesafe - lognormal dağılım (çoğu uzak, birkaçı çok yakın)
    min_distance_km = rng.lognormal(mean=2.5, sigma=1.5, size=n_samples)
    min_distance_km = np.clip(min_distance_km, 0.01, 500)

    # Göreceli hız - yörünge tipine bağlı
    # LEO: 7-15 km/s (yüksek göreceli hız), GEO: 0.1-3 km/s (düşük)
    relative_velocity_km_s = np.where(
        orbit_type == "LEO",
        rng.uniform(5, 15, n_samples),
        rng.uniform(0.05, 3, n_samples),
    )

    # Yörünge eğim farkı (derece)
    inclination_diff_deg = rng.exponential(3, n_samples)

    # Eksantriklik
    eccentricity_debris = rng.exponential(0.008, n_samples).clip(0, 0.4)

    # RAAN farkı
    raan_diff_deg = rng.uniform(0, 180, n_samples)

    # TCA'ya kalan süre
    time_to_tca_hours = rng.exponential(8, n_samples).clip(0.1, 168)

    # Çöp boyutu (cm) - güç dağılımı (çoğu küçük)
    debris_size_cm = rng.pareto(1.5, n_samples) * 2 + 0.5
    debris_size_cm = np.clip(debris_size_cm, 0.5, 100)

    # Pozisyon belirsizliği (km) - TCA'ya mesafeye orantılı
    position_uncertainty_km = 0.1 + 0.05 * time_to_tca_hours + rng.exponential(0.3, n_samples)

    # Yaklaşma açısı (derece) - 0=head-on, 90=yandan
    approach_angle_deg = rng.uniform(0, 180, n_samples)

    # --- Feature Engineering (türetilmiş özellikler) ---
    altitude_diff_km = abs(sat_altitude_km - debris_altitude_km)
    closing_speed_km_s = relative_velocity_km_s * np.cos(np.radians(approach_angle_deg / 2))
    closing_speed_km_s = np.abs(closing_speed_km_s)

    # Çarpışma enerjisi (kinetik enerji göstergesi) - J/g cinsinden normalize
    # E = 0.5 * m * v^2, m ~ debris_size^3 (hacimsel)
    collision_energy_log = np.log1p(debris_size_cm ** 2 * relative_velocity_km_s ** 2)

    # Yörünge enerjisi farkı (spesifik orbital enerji)
    mu = 398600.4418
    r_sat = 6371 + sat_altitude_km
    r_deb = 6371 + debris_altitude_km
    orbital_energy_diff = abs(-mu / (2 * r_sat) - (-mu / (2 * r_deb)))

    # Mesafe/hız oranı (time-to-collision proxy)
    miss_distance_rate = min_distance_km / (relative_velocity_km_s + 0.01)

    # Birleşik nesne yarıçapı (m -> km)
    sat_radius_km = 0.005  # ~5m uydu
    debris_radius_km = debris_size_cm / 100000  # cm -> km
    combined_radius_km = sat_radius_km + debris_radius_km

    # Geçiş sıklığı göstergesi (aynı yörünge bölgesindeki yoğunluk)
    # LEO'da daha yoğun
    congestion_factor = np.where(orbit_type == "LEO", 1.5, 0.3)
    congestion_factor *= np.exp(-altitude_diff_km / 200)

    # Zaman bazlı risk faktörü (yakınlaştıkça risk artar)
    time_risk_factor = 1.0 / (1.0 + time_to_tca_hours / 6)

    # --- DataFrame oluştur ---
    df = pd.DataFrame({
        # Ham özellikler
        "min_distance_km": min_distance_km,
        "relative_velocity_km_s": relative_velocity_km_s,
        "sat_altitude_km": sat_altitude_km,
        "debris_altitude_km": debris_altitude_km,
        "inclination_diff_deg": inclination_diff_deg,
        "eccentricity_debris": eccentricity_debris,
        "raan_diff_deg": raan_diff_deg,
        "time_to_tca_hours": time_to_tca_hours,
        "debris_size_cm": debris_size_cm,
        "approach_angle_deg": approach_angle_deg,
        "position_uncertainty_km": position_uncertainty_km,
        # Türetilmiş özellikler
        "altitude_diff_km": altitude_diff_km,
        "closing_speed_km_s": closing_speed_km_s,
        "collision_energy_log": collision_energy_log,
        "orbital_energy_diff": orbital_energy_diff,
        "miss_distance_rate": miss_distance_rate,
        "congestion_factor": congestion_factor,
        "time_risk_factor": time_risk_factor,
        # Metadata
        "orbit_type": orbit_type,
    })

    # --- Fizik tabanlı label üretimi (multi-class) ---
    # NASA tarzı çarpışma olasılığı
    nasa_prob = _mahalanobis_collision_prob(
        min_distance_km, combined_radius_km, position_uncertainty_km
    )

    # Ek risk faktörleri
    risk_score = (
        np.log1p(nasa_prob * 1e6) * 2.0              # NASA olasılığı (dominant)
        + np.log1p(relative_velocity_km_s) * 0.8      # Hız etkisi
        - np.log1p(min_distance_km) * 1.5             # Mesafe etkisi
        - np.log1p(altitude_diff_km) * 0.5            # Yükseklik farkı
        + np.log1p(debris_size_cm) * 0.3              # Çöp boyutu etkisi
        + time_risk_factor * 1.0                       # Zaman yakınlığı
        + congestion_factor * 0.4                      # Yörünge yoğunluğu
        + rng.normal(0, 0.2, n_samples)                # Gürültü
    )

    # Multi-class: 4 seviye
    p20 = np.percentile(risk_score, 20)
    p55 = np.percentile(risk_score, 55)
    p85 = np.percentile(risk_score, 85)

    # 0=Güvenli, 1=Düşük, 2=Yüksek, 3=Kritik
    df["risk_level"] = np.digitize(risk_score, bins=[p20, p55, p85])

    # Binary label da oluştur (geriye uyumluluk)
    df["collision_risk"] = (df["risk_level"] >= 2).astype(int)

    # Risk skoru da sakla (regresyon için)
    df["risk_score"] = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())

    return df


# ---------------------------------------------------------------------------
# 2) FEATURE LİSTESİ
# ---------------------------------------------------------------------------

FEATURES = [
    # Ham
    "min_distance_km", "relative_velocity_km_s", "sat_altitude_km",
    "debris_altitude_km", "inclination_diff_deg", "eccentricity_debris",
    "raan_diff_deg", "time_to_tca_hours", "debris_size_cm",
    "approach_angle_deg", "position_uncertainty_km",
    # Türetilmiş
    "altitude_diff_km", "closing_speed_km_s", "collision_energy_log",
    "orbital_energy_diff", "miss_distance_rate", "congestion_factor",
    "time_risk_factor",
]

FEATURE_NAMES_TR = {
    "min_distance_km": "Min Mesafe (km)",
    "relative_velocity_km_s": "Göreceli Hız (km/s)",
    "sat_altitude_km": "Uydu Yüksekliği (km)",
    "debris_altitude_km": "Çöp Yüksekliği (km)",
    "inclination_diff_deg": "Eğim Farkı (°)",
    "eccentricity_debris": "Eksantriklik",
    "raan_diff_deg": "RAAN Farkı (°)",
    "time_to_tca_hours": "TCA'ya Süre (saat)",
    "debris_size_cm": "Çöp Boyutu (cm)",
    "approach_angle_deg": "Yaklaşma Açısı (°)",
    "position_uncertainty_km": "Pozisyon Belirsizliği (km)",
    "altitude_diff_km": "Yükseklik Farkı (km)",
    "closing_speed_km_s": "Kapanma Hızı (km/s)",
    "collision_energy_log": "Çarpışma Enerjisi (log)",
    "orbital_energy_diff": "Yörünge Enerji Farkı",
    "miss_distance_rate": "Mesafe/Hız Oranı",
    "congestion_factor": "Yoğunluk Faktörü",
    "time_risk_factor": "Zaman Risk Faktörü",
}

RISK_LABELS = {0: "Güvenli", 1: "Düşük", 2: "Yüksek", 3: "Kritik"}
RISK_COLORS = {0: "#00cc44", 1: "#88cc00", 2: "#ffaa00", 3: "#E30A17"}


# ---------------------------------------------------------------------------
# 3) MODEL EĞİTİMİ + KARŞILAŞTIRMA
# ---------------------------------------------------------------------------

def _build_models(use_xgboost=True):
    """Model sözlüğü oluştur."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=42, solver="saga", n_jobs=-1,
        ),
    }

    if use_xgboost:
        try:
            from xgboost import XGBClassifier
            models["XGBoost"] = XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, use_label_encoder=False,
                eval_metric="mlogloss", verbosity=0,
            )
        except ImportError:
            pass

    return models


def train_all_models(df=None):
    """Tüm modelleri eğit, karşılaştır, ensemble oluştur.

    Returns:
        dict: Her şeyi içeren kapsamlı sonuç sözlüğü
    """
    if df is None:
        df = generate_training_data()

    X = df[FEATURES]
    y_multi = df["risk_level"]    # 4-class
    y_binary = df["collision_risk"]  # 2-class

    # Scaling (LogReg için önemli)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES, index=X.index)

    # Train/test split
    X_train, X_test, y_train_m, y_test_m = train_test_split(
        X_scaled, y_multi, test_size=0.2, random_state=42, stratify=y_multi
    )
    y_train_b = (y_train_m >= 2).astype(int)
    y_test_b = (y_test_m >= 2).astype(int)

    # --- Her model için eğit + cross-validate ---
    models = _build_models()
    model_results = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name, model in models.items():
        # Multi-class eğitim
        model.fit(X_train, y_train_m)
        y_pred_m = model.predict(X_test)

        # Binary metrikler (risk >= 2 mi?)
        y_pred_b = (y_pred_m >= 2).astype(int)

        # Olasılık (varsa)
        if hasattr(model, "predict_proba"):
            y_prob_m = model.predict_proba(X_test)
            # Binary prob: P(risk >= 2)
            y_prob_b = y_prob_m[:, 2:].sum(axis=1) if y_prob_m.shape[1] > 2 else y_prob_m[:, 1]
        else:
            y_prob_b = y_pred_b.astype(float)

        # Cross-validation (multi-class accuracy)
        cv_scores = cross_val_score(model, X_train, y_train_m, cv=cv, scoring="accuracy")

        # ROC (binary)
        fpr, tpr, _ = roc_curve(y_test_b, y_prob_b)
        roc_auc = auc(fpr, tpr)

        # Precision-Recall
        precision_arr, recall_arr, _ = precision_recall_curve(y_test_b, y_prob_b)
        pr_auc = auc(recall_arr, precision_arr)

        model_results[name] = {
            "model": model,
            "accuracy_multi": accuracy_score(y_test_m, y_pred_m),
            "accuracy_binary": accuracy_score(y_test_b, y_pred_b),
            "f1_binary": f1_score(y_test_b, y_pred_b),
            "report_multi": classification_report(y_test_m, y_pred_m, output_dict=True),
            "report_binary": classification_report(y_test_b, y_pred_b, output_dict=True),
            "confusion_matrix_multi": confusion_matrix(y_test_m, y_pred_m),
            "confusion_matrix_binary": confusion_matrix(y_test_b, y_pred_b),
            "roc": {"fpr": fpr, "tpr": tpr, "auc": roc_auc},
            "pr": {"precision": precision_arr, "recall": recall_arr, "auc": pr_auc},
            "cv_scores": cv_scores,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred_multi": y_pred_m,
            "y_pred_binary": y_pred_b,
            "y_prob_binary": y_prob_b,
        }

        # Feature importance (varsa)
        if hasattr(model, "feature_importances_"):
            imp = dict(zip(FEATURES, model.feature_importances_))
            model_results[name]["feature_importance"] = dict(
                sorted(imp.items(), key=lambda x: x[1], reverse=True)
            )

    # --- Ensemble Voting Classifier ---
    estimators = [(name, m["model"]) for name, m in model_results.items()
                  if hasattr(m["model"], "predict_proba")]

    ensemble = VotingClassifier(estimators=estimators, voting="soft")
    ensemble.fit(X_train, y_train_m)

    y_pred_ens = ensemble.predict(X_test)
    y_prob_ens_m = ensemble.predict_proba(X_test)
    y_pred_ens_b = (y_pred_ens >= 2).astype(int)
    y_prob_ens_b = y_prob_ens_m[:, 2:].sum(axis=1) if y_prob_ens_m.shape[1] > 2 else y_prob_ens_m[:, 1]

    fpr_e, tpr_e, _ = roc_curve(y_test_b, y_prob_ens_b)
    roc_auc_e = auc(fpr_e, tpr_e)
    pr_p, pr_r, _ = precision_recall_curve(y_test_b, y_prob_ens_b)

    model_results["Ensemble (Soft Voting)"] = {
        "model": ensemble,
        "accuracy_multi": accuracy_score(y_test_m, y_pred_ens),
        "accuracy_binary": accuracy_score(y_test_b, y_pred_ens_b),
        "f1_binary": f1_score(y_test_b, y_pred_ens_b),
        "report_multi": classification_report(y_test_m, y_pred_ens, output_dict=True),
        "confusion_matrix_multi": confusion_matrix(y_test_m, y_pred_ens),
        "confusion_matrix_binary": confusion_matrix(y_test_b, y_pred_ens_b),
        "roc": {"fpr": fpr_e, "tpr": tpr_e, "auc": roc_auc_e},
        "pr": {"precision": pr_p, "recall": pr_r, "auc": auc(pr_r, pr_p)},
        "cv_scores": np.array([roc_auc_e]),
        "cv_mean": accuracy_score(y_test_m, y_pred_ens),
        "cv_std": 0.0,
        "y_pred_multi": y_pred_ens,
        "y_pred_binary": y_pred_ens_b,
        "y_prob_binary": y_prob_ens_b,
    }

    # --- En iyi modeli seç ---
    best_name = max(model_results, key=lambda k: model_results[k]["roc"]["auc"])

    return {
        "model_results": model_results,
        "best_model_name": best_name,
        "best_model": model_results[best_name]["model"],
        "ensemble": ensemble,
        "scaler": scaler,
        "X_test": X_test,
        "y_test_multi": y_test_m,
        "y_test_binary": y_test_b,
        "X_train": X_train,
        "y_train_multi": y_train_m,
        "features": FEATURES,
        "df": df,
    }


# ---------------------------------------------------------------------------
# 4) CONJUNCTION → ML FEATURE DÖNÜŞTÜRÜCÜ
# ---------------------------------------------------------------------------

def conjunction_to_features(conjunction, sat_altitude_km=None):
    """Collision modülü çıktısını ML feature dict'ine dönüştür.

    Args:
        conjunction: find_conjunctions() çıktısından tek bir dict
            Beklenen anahtarlar: min_distance_km, relative_velocity, tca,
            sat_position, debris_position, size_cm, parent
        sat_altitude_km: Uydu yüksekliği (verilmezse pozisyondan hesaplanır)

    Returns:
        dict: ML modeline girdi olarak kullanılabilir feature sözlüğü
    """
    from orbital.propagator import eci_to_geodetic
    from datetime import datetime

    # Pozisyonlardan yükseklik hesapla
    sat_pos = conjunction.get("sat_position")
    deb_pos = conjunction.get("debris_position")

    if sat_altitude_km is None and sat_pos is not None:
        _, _, sat_altitude_km = eci_to_geodetic(sat_pos)

    if deb_pos is not None:
        _, _, debris_altitude_km = eci_to_geodetic(deb_pos)
    else:
        debris_altitude_km = sat_altitude_km + 10 if sat_altitude_km else 600

    if sat_altitude_km is None:
        sat_altitude_km = 600

    # Ham özellikler
    min_dist = conjunction.get("min_distance_km", 50)
    rel_vel = conjunction.get("relative_velocity", 7.0)
    size_cm = conjunction.get("size_cm", 10)

    # TCA'ya kalan süre
    tca = conjunction.get("tca")
    if tca and isinstance(tca, datetime):
        time_to_tca = max(0.1, (tca - datetime.utcnow()).total_seconds() / 3600)
    else:
        time_to_tca = 12.0

    # Varsayılan yörünge farkları (tam TLE bilgisi olmadan tahmin)
    inc_diff = conjunction.get("inclination_diff_deg", 2.0)
    ecc = conjunction.get("eccentricity_debris", 0.01)
    raan_diff = conjunction.get("raan_diff_deg", 10.0)
    approach_angle = conjunction.get("approach_angle_deg", 45.0)
    pos_uncertainty = conjunction.get("position_uncertainty_km", 0.5)

    # Türetilmiş özellikler
    alt_diff = abs(sat_altitude_km - debris_altitude_km)
    closing_speed = abs(rel_vel * np.cos(np.radians(approach_angle / 2)))
    energy_log = np.log1p(size_cm ** 2 * rel_vel ** 2)

    mu = 398600.4418
    r_sat = 6371 + sat_altitude_km
    r_deb = 6371 + debris_altitude_km
    orb_e_diff = abs(-mu / (2 * r_sat) - (-mu / (2 * r_deb)))

    miss_rate = min_dist / (rel_vel + 0.01)
    is_leo = sat_altitude_km < 2000
    congestion = (1.5 if is_leo else 0.3) * np.exp(-alt_diff / 200)
    time_risk = 1.0 / (1.0 + time_to_tca / 6)

    return {
        "min_distance_km": min_dist,
        "relative_velocity_km_s": rel_vel,
        "sat_altitude_km": sat_altitude_km,
        "debris_altitude_km": debris_altitude_km,
        "inclination_diff_deg": inc_diff,
        "eccentricity_debris": ecc,
        "raan_diff_deg": raan_diff,
        "time_to_tca_hours": time_to_tca,
        "debris_size_cm": size_cm,
        "approach_angle_deg": approach_angle,
        "position_uncertainty_km": pos_uncertainty,
        "altitude_diff_km": alt_diff,
        "closing_speed_km_s": closing_speed,
        "collision_energy_log": energy_log,
        "orbital_energy_diff": orb_e_diff,
        "miss_distance_rate": miss_rate,
        "congestion_factor": congestion,
        "time_risk_factor": time_risk,
    }


# ---------------------------------------------------------------------------
# 5) SHAP AÇIKLANABILIRLIK
# ---------------------------------------------------------------------------

def compute_shap_values(model, X_sample, max_samples=200):
    """SHAP değerlerini hesapla.

    Returns:
        shap.Explanation veya None (shap kurulu değilse)
    """
    try:
        import shap

        if hasattr(model, "estimators_"):
            # Tree-based model
            explainer = shap.TreeExplainer(model)
        else:
            # Genel model
            explainer = shap.KernelExplainer(model.predict_proba, X_sample.iloc[:50])

        X_subset = X_sample.iloc[:max_samples]
        shap_values = explainer.shap_values(X_subset)

        return {
            "shap_values": shap_values,
            "explainer": explainer,
            "X_subset": X_subset,
        }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5) ZAMAN SERİSİ RİSK TAHMİNİ
# ---------------------------------------------------------------------------

def generate_risk_timeline(model, scaler, base_conjunction, hours=48, steps=100):
    """Bir yakın geçiş senaryosu için zaman bazlı risk trendi üret.

    Args:
        model: Eğitilmiş model
        scaler: StandardScaler
        base_conjunction: dict (feature değerleri)
        hours: Toplam zaman penceresi
        steps: Adım sayısı

    Returns:
        dict: times, risk_scores, risk_levels
    """
    times = np.linspace(0, hours, steps)
    risk_scores = []
    risk_levels = []

    for t in times:
        # Zaman ilerledikçe parametreler değişir
        conj = base_conjunction.copy()
        conj["time_to_tca_hours"] = max(0.1, base_conjunction["time_to_tca_hours"] - t)

        # Mesafe TCA'ya yaklaştıkça azalır (parabolik yaklaşma)
        tca_time = base_conjunction["time_to_tca_hours"]
        t_norm = (tca_time - conj["time_to_tca_hours"]) / max(tca_time, 0.1)
        dist_factor = 1 - 0.8 * np.exp(-(1 - t_norm)**2 / 0.1)  # TCA'ya yakınken minimum
        conj["min_distance_km"] = base_conjunction["min_distance_km"] * max(0.3, dist_factor)

        # time_risk_factor güncelle
        conj["time_risk_factor"] = 1.0 / (1.0 + conj["time_to_tca_hours"] / 6)

        pred = predict_conjunction_risk(model, scaler, conj)
        risk_scores.append(pred["probability"])
        risk_levels.append(pred["risk_level_num"])

    return {
        "times_hours": times.tolist(),
        "risk_scores": risk_scores,
        "risk_levels": risk_levels,
    }


# ---------------------------------------------------------------------------
# 6) TAHMİN FONKSİYONU
# ---------------------------------------------------------------------------

def predict_conjunction_risk(model, scaler, conjunction_data):
    """Tek bir yakın geçiş için risk tahmini.

    Args:
        model: Eğitilmiş model
        scaler: StandardScaler
        conjunction_data: dict

    Returns:
        dict: probability, risk_level, risk_level_num, confidence
    """
    X_df = pd.DataFrame([[conjunction_data.get(f, 0) for f in FEATURES]], columns=FEATURES)
    X_scaled = pd.DataFrame(scaler.transform(X_df), columns=FEATURES)

    proba = model.predict_proba(X_scaled)[0]
    pred_class = model.predict(X_scaled)[0]

    # Binary olasılık (risk >= 2)
    high_risk_prob = proba[2:].sum() if len(proba) > 2 else proba[1] if len(proba) > 1 else 0

    # Güven skoru (en yüksek olasılık)
    confidence = proba.max()

    level_names = {0: "safe", 1: "low", 2: "warning", 3: "danger"}
    level_labels = RISK_LABELS  # {0: "Güvenli", 1: "Düşük", 2: "Yüksek", 3: "Kritik"}

    return {
        "probability": float(high_risk_prob),
        "risk_level": level_names.get(pred_class, "safe"),
        "risk_level_num": int(pred_class),
        "risk_label": level_labels.get(pred_class, "Güvenli"),
        "confidence": float(confidence),
        "class_probabilities": {
            RISK_LABELS[i]: float(p) for i, p in enumerate(proba) if i < len(RISK_LABELS)
        },
        "percentage": f"%{high_risk_prob*100:.1f}",
    }


# ---------------------------------------------------------------------------
# 7) GERİYE UYUMLULUK
# ---------------------------------------------------------------------------

def train_model(df=None):
    """Eski API uyumluluğu - train_all_models'e yönlendirir."""
    results = train_all_models(df)
    best = results["model_results"][results["best_model_name"]]

    return {
        "model": results["best_model"],
        "accuracy": best["accuracy_binary"],
        "report": best.get("report_binary", best.get("report_multi", {})),
        "confusion_matrix": best["confusion_matrix_binary"],
        "feature_importance": best.get("feature_importance", {}),
        "roc": best["roc"],
        "X_test": results["X_test"],
        "y_test": results["y_test_binary"],
        "y_pred": best["y_pred_binary"],
        "y_prob": best["y_prob_binary"],
        "features": FEATURES,
        # Yeni alanlar
        "all_results": results,
        "scaler": results["scaler"],
    }
