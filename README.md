# ☾ ★ UZAY KALKAN — Turkish Debris Tracker

> **Uzay Çöpü Takip ve Çarpışma Önleme Sistemi**
> Türk uydularının yörüngesindeki uzay çöpünü tespit eden, çarpışma riskini tahmin eden ve kaçınma manevrası öneren makine öğrenmesi tabanlı bir sistem.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18+-3F4F75?logo=plotly&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-006400)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Early%20Development-orange)

---

## ⚠️ Geliştirme Durumu

> **Bu proje aktif olarak geliştirilmektedir ve henüz erken aşamadadır.**
>
> - 🚧 Türkiye Uzay Ajansı Hackathon 2026 kapsamında başlatıldı
> - 🔬 Sentetik veri ve simülasyonlar kullanılıyor — henüz canlı TLE akışı entegre değil
> - 🧪 ML modeli eğitilmiş ve entegre edilmiş durumda, ancak gerçek uzay gözetimi verileriyle doğrulanmadı
> - 📝 Feature'lar ve görselleştirmeler aktif olarak iyileştiriliyor
> - 💡 Katkı, öneri ve eleştirilere açığım — issue/PR açmaktan çekinmeyin!

---

## 📖 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Özellikler](#-özellikler)
- [Mimari](#-mimari)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Sayfalar ve Modüller](#-sayfalar-ve-modüller)
- [Makine Öğrenmesi Detayları](#-makine-öğrenmesi-detayları)
- [Yörünge Mekaniği](#-yörünge-mekaniği)
- [Proje Yapısı](#-proje-yapısı)
- [Yol Haritası](#-yol-haritası)
- [Katkı](#-katkı)
- [Lisans](#-lisans)

---

## 🚀 Proje Hakkında

**UZAY KALKAN**, Türk uydularının (TÜRKSAT, GÖKTÜRK, İMECE, RASAT serileri) yörüngelerinde bulunan uzay çöpü ile olası çarpışmalarını tespit eden, değerlendiren ve önleyen bir karar destek sistemidir.

Düşük Dünya yörüngesi (LEO) ve jeostatik yörünge (GEO) civarında dolaşan 36.000'den fazla izlenebilir nesne (10 cm üzeri) mevcuttur. Bu çöpler, aktif uydularla çarpışma riski oluşturmaktadır — Kessler Sendromu senaryosu ise yörünge kullanımını yıllarca imkansız hale getirebilir.

### Çözülen Problem

- **Tespit**: Yerden gözlem sistemleriyle uzay çöpü parçalarının görüntü işleme ile tespit edilmesi
- **Takip**: Tespit edilen çöpün yörünge propagasyonu ile takibi
- **Tahmin**: Aktif uydularla yakın geçiş (conjunction) tespiti ve ML ile risk tahmini
- **Önleme**: Risk durumuna göre optimum Hohmann kaçınma manevrasının hesaplanması

---

## ✨ Özellikler

### 📊 Merkezi Dashboard
- 14 Türk uydusu için gerçek zamanlı durum izleme
- ML tabanlı çarpışma uyarı sayıları
- Yörünge tipi ve risk seviyesi dağılımı

### 🌍 3D Yörünge Görselleştirme
- Plotly tabanlı interaktif 3D Dünya küresi
- Canlı uydu pozisyonları ve yörünge çizgileri
- Uzay çöpü bulutunun 3D gösterimi
- ML risk skoruna göre renkli yakın geçiş marker'ları

### 🔭 Görüntü İşleme (Teleskop Simülasyonu)
- Sentetik yıldız alanı üretimi
- Hareketli çöp parçalarının simülasyonu
- OpenCV frame-difference algoritması ile tespit
- Gerçek zamanlı tespit istatistikleri

### ⚠️ Çarpışma Analizi Motoru
- Conjunction (yakın geçiş) tespit algoritması
- NASA Conjunction Assessment metodolojisi (Mahalanobis mesafesi)
- ML entegre 4 seviyeli risk sınıflandırması
- Mesafe-zaman grafikleri

### 🚀 Hohmann Kaçınma Manevrası
- Klasik yörünge mekaniği formülleri
- Delta-v (ΔV) hesaplama
- Tsiolkovsky roket denklemi ile yakıt maliyeti
- Çıkış + dönüş manevra planlama
- 2D manevra diyagramı

### 🤖 Makine Öğrenmesi (9/10 Seviye)
- **5 model karşılaştırması**: Random Forest, Gradient Boosting, XGBoost, Logistic Regression, Ensemble (Soft Voting)
- **18 fizik tabanlı özellik** (11 ham + 7 türetilmiş)
- **4 seviyeli risk**: Güvenli / Düşük / Yüksek / Kritik
- **Cross-validation** (3-fold stratified)
- **SHAP açıklanabilirlik** (waterfall + beeswarm plot)
- **Zaman serisi risk projeksiyonu**

---

## 🏗️ Mimari

Sistem **merkezi veri pipeline** prensibiyle çalışır. Tüm sayfalar tek bir kaynak (`core.py`) üzerinden paylaşılan veriye erişir:

```
┌─────────────────────────────────────────────────────┐
│                   core.py                            │
│  (st.cache_resource, tek başlatma, 10dk cache)      │
│                                                      │
│  1. TLE Yükleme (14 Türk uydusu)                    │
│  2. Sentetik Çöp Üretimi (500 parça)                │
│  3. Pozisyon Propagasyonu (SGP4)                    │
│  4. ML Model Eğitimi (5 model)                      │
│  5. Conjunction Tarama (LEO uyduları)               │
│  6. ML Risk Skorlaması                              │
└────────────────┬────────────────────────────────────┘
                 │
    ┌────────────┼────────────┬──────────────┐
    │            │            │              │
    ▼            ▼            ▼              ▼
┌────────┐ ┌──────────┐ ┌───────────┐ ┌──────────────┐
│Dashboard│ │3D Globe │ │Collision  │ │Model Details │
│KPI+ML   │ │Risk     │ │Analysis+  │ │Metrics+SHAP  │
│uyarılar │ │renkleri │ │Manevra    │ │açıklanabilir │
└────────┘ └──────────┘ └───────────┘ └──────────────┘
```

---

## 🛠️ Kullanılan Teknolojiler

### Backend / ML
| Teknoloji | Sürüm | Amaç |
|-----------|-------|------|
| **Python** | 3.10+ | Ana dil |
| **sgp4** | 2.22+ | TLE parsing + yörünge propagasyonu (SGP4/SDP4 modelleri) |
| **astropy** | 6.0+ | Astronomi zaman dönüşümleri, koordinat sistemleri |
| **NumPy** | 1.24+ | Vektör/matris işlemleri |
| **SciPy** | 1.11+ | Bilimsel hesaplamalar, optimizasyon |
| **Pandas** | 2.0+ | Veri çerçeveleri ve analiz |
| **scikit-learn** | 1.3+ | Random Forest, Gradient Boosting, Logistic Regression, VotingClassifier, StandardScaler, cross-validation |
| **XGBoost** | 3.2 | Gradient boosting (en yüksek performans modeli) |
| **SHAP** | 0.49+ | Model açıklanabilirlik (TreeExplainer, KernelExplainer) |

### Görüntü İşleme
| Teknoloji | Amaç |
|-----------|------|
| **OpenCV** (opencv-python-headless 4.8+) | Frame differencing, SimpleBlobDetector, morfolojik işlemler |

### Frontend / Görselleştirme
| Teknoloji | Amaç |
|-----------|------|
| **Streamlit** 1.30+ | Multi-page web dashboard |
| **Plotly** 5.18+ | 3D küre (Surface, Scatter3d), 2D grafikler, Indicator gauge |

### Veri Kaynakları
- **CelesTrak** (opsiyonel online TLE çekimi, `requests` ile)
- **Hardcoded TLE fallback** — 14 Türk uydusu için güvenli yedek veri (`data/turkish_sats.json`)
- **Sentetik çöp** — Fiziksel olarak tutarlı perturbasyonla üretilen 500 parça

### Yörünge Mekaniği Modelleri
- **SGP4/SDP4**: Two-Line Element Set propagasyonu (NORAD modeli)
- **Hohmann Transfer**: Klasik iki-yanmalı yörünge transferi
- **Tsiolkovsky Roket Denklemi**: Yakıt maliyeti hesabı
- **NASA Conjunction Assessment**: Mahalanobis tabanlı çarpışma olasılığı

---

## 📦 Kurulum

### Gereksinimler
- Python 3.10 veya üzeri
- Windows / macOS / Linux

### Adımlar

```bash
# Repo'yu klonla
git clone https://github.com/Nananisnana/turkish-debris-tracker.git
cd turkish-debris-tracker

# (Opsiyonel) Sanal ortam oluştur
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Bağımlılıkları kur
pip install -r requirements.txt

# XGBoost ve SHAP (requirements.txt'te yoksa)
pip install xgboost shap
```

---

## 🚀 Kullanım

```bash
streamlit run app.py
```

Uygulama varsayılan olarak `http://localhost:8501` adresinde açılır. İlk yüklemede **~20-30 saniye** sürebilir (ML modelleri eğitilir ve conjunction taraması yapılır). Sonraki sayfa geçişleri cache'den anlık gelir.

---

## 📄 Sayfalar ve Modüller

### 1. 📊 Dashboard (`pages/1_Dashboard.py`)
Genel sistem bakışı. Gerçek zamanlı KPI kartları:
- Aktif uydular / takip edilen çöp sayısı
- ML tabanlı çarpışma uyarı adedi
- En yakın geçiş mesafesi
- Uydu durum tablosu (yükseklik, hız, periyot)
- ML tahminli yakın geçiş listesi

### 2. 🌍 3D Globe (`pages/2_3D_Globe.py`)
İnteraktif 3D Dünya görselleştirmesi:
- Plotly `Surface` ile tekstürlenmiş Dünya küresi
- Her uydu için renkli yörünge çizgileri
- Çöp parçaları kırmızı scatter cloud
- Yakın geçiş marker'ları (ML risk rengine göre)
- Uydu seçimi, yörünge süresi slider'ı

### 3. 🔭 Image Detection (`pages/3_Image_Detection.py`)
Teleskop simülasyonu ve tespit:
- Sentetik yıldız alanı (Gaussian PSF)
- Hareketli çöp parçaları (streak efekti)
- Frame-difference algoritması
- Morfolojik işlemler (opening + dilation)
- Kontur tabanlı bounding box
- Tespit oranı ve hassasiyet ayarları

### 4. ⚠️ Collision Analysis (`pages/4_Collision_Analysis.py`)
Çarpışma analizi ve manevra planlama:
- Uydu seçimi + zaman penceresi
- Conjunction tespit (find_conjunctions)
- ML risk tahmini + sınıf olasılıkları
- Mesafe-zaman grafiği
- Hohmann kaçınma manevra planı (ΔV, yakıt, süre)
- 2D manevra diyagramı

### 5. 🤖 Model Detayları (`pages/5_ML_Prediction.py`)
ML model metrikleri ve açıklanabilirlik (5 tab):
- **Model Karşılaştırma**: 5 modelin ROC, PR, confusion matrix, radar chart
- **Feature Analizi**: Feature importance, dağılım, korelasyon matrisi
- **Canlı Tahmin**: İnteraktif parametre ayarı + gauge chart
- **Zaman Serisi Risk**: Risk trend projeksiyonu (dR/dt)
- **SHAP Açıklanabilirlik**: Waterfall + Beeswarm plotları

---

## 🤖 Makine Öğrenmesi Detayları

### Veri Üretimi
NASA Conjunction Assessment metodolojisinden ilham alan fizik tabanlı sentetik veri:
- **3000 örnek**, dengeli dağılım (4 sınıf)
- Lognormal mesafe dağılımı (gerçekçi)
- LEO/GEO yörünge ayrımı (%65/%35)
- Mahalanobis collision probability formülü

### Özellikler (18 adet)

**Ham Özellikler (11):**
- min_distance_km, relative_velocity_km_s
- sat_altitude_km, debris_altitude_km
- inclination_diff_deg, eccentricity_debris
- raan_diff_deg, time_to_tca_hours
- debris_size_cm, approach_angle_deg, position_uncertainty_km

**Türetilmiş Özellikler (7):**
- altitude_diff_km — yükseklik farkı
- closing_speed_km_s — kapanma hızı
- collision_energy_log — çarpışma enerjisi (log)
- orbital_energy_diff — yörünge enerji farkı (spesifik)
- miss_distance_rate — mesafe/hız oranı
- congestion_factor — yörünge yoğunluk faktörü
- time_risk_factor — zaman yakınlığı faktörü

### Modeller

| Model | Hiperparametreler | Tipik Performans |
|-------|-------------------|-------------------|
| Random Forest | 100 ağaç, max_depth=12, min_samples_leaf=5 | Acc ~89%, AUC ~0.996 |
| Gradient Boosting | 100 boosting, max_depth=5, lr=0.1 | Acc ~89%, AUC ~0.995 |
| XGBoost | 100 boosting, max_depth=6, lr=0.1, colsample_bytree=0.8 | Acc ~91%, AUC ~0.996 |
| Logistic Regression | saga solver, L2 regularization | Acc ~80%, AUC ~0.986 |
| **Ensemble (Soft Voting)** | 4 modelin olasılık ortalaması | **Acc ~91%, AUC ~0.997** |

### Açıklanabilirlik
- **SHAP TreeExplainer**: Tree-based modeller için hızlı (XGBoost, RF, GBM)
- **Beeswarm plot**: Her özelliğin her örnekteki etkisi
- **Feature importance**: Model bazlı ve SHAP bazlı karşılaştırma

---

## 🛰️ Yörünge Mekaniği

### SGP4 Propagator
NORAD'ın standart uydu propagasyon modeli. TLE (Two-Line Element) verilerini kullanarak uydu pozisyonunu (ECI referans sisteminde) hesaplar.

### Hohmann Transfer Formülleri
İki dairesel yörünge arasındaki minimum enerji transferi:

```
v₁_circular = √(μ/r₁)
v₂_circular = √(μ/r₂)

ΔV₁ = |√(μ(2/r₁ − 2/(r₁+r₂))) − v₁_circular|
ΔV₂ = |v₂_circular − √(μ(2/r₂ − 2/(r₁+r₂)))|

Toplam ΔV = ΔV₁ + ΔV₂
Transfer süresi = π · √((r₁+r₂)³ / (8μ))
```

### Tsiolkovsky Roket Denklemi
```
Δm = m₀ · (1 − e^(−ΔV / (Isp·g₀)))
```
- Isp = 300 s (tipik kimyasal itici)
- g₀ = 9.80665 m/s²

### NASA Conjunction Probability (Mahalanobis)
```
P = (r²_combined / (2σ²)) · exp(−d² / (2σ²))
```
- d: miss distance (yakın geçiş mesafesi)
- r_combined: birleşik nesne yarıçapı
- σ: pozisyon belirsizliği

---

## 📁 Proje Yapısı

```
turkish-debris-tracker/
├── app.py                      # Ana Streamlit uygulaması + merkezi başlatma
├── core.py                     # Merkezi veri pipeline (cache'lenmiş)
├── config.py                   # Sabitler, uydu kataloğu, renkler
├── requirements.txt            # Python bağımlılıkları
├── LICENSE                     # MIT lisansı
├── README.md                   # Bu dosya
│
├── data/                       # Veri modülleri
│   ├── tle_loader.py           # CelesTrak + JSON fallback
│   ├── debris_generator.py     # Sentetik çöp üretimi
│   └── turkish_sats.json       # 14 Türk uydusu TLE verisi
│
├── orbital/                    # Yörünge mekaniği
│   ├── propagator.py           # SGP4 wrapper + koordinat dönüşümü
│   ├── collision.py            # Conjunction tespit + olasılık
│   └── maneuver.py             # Hohmann transfer + yakıt
│
├── vision/                     # Görüntü işleme
│   ├── starfield.py            # Sentetik yıldız alanı
│   └── detector.py             # OpenCV çöp tespiti
│
├── ml/                         # Makine öğrenmesi
│   └── predictor.py            # Veri üretimi, 5 model, SHAP, zaman serisi
│
├── viz/                        # Görselleştirme
│   ├── globe3d.py              # 3D Plotly Dünya + yörüngeler
│   ├── charts.py               # 2D grafikler
│   └── theme.py                # Türk temalı Streamlit CSS
│
└── pages/                      # Streamlit sayfaları (otomatik route)
    ├── 1_Dashboard.py
    ├── 2_3D_Globe.py
    ├── 3_Image_Detection.py
    ├── 4_Collision_Analysis.py
    └── 5_ML_Prediction.py
```

---

## 🗺️ Yol Haritası

### Yakın Vade (Erken Geliştirme)
- [ ] Canlı CelesTrak TLE entegrasyonu (otomatik güncelleme)
- [ ] Gerçek uzay çöpü katalog verisi (Space-Track.org API)
- [ ] Ground track 2D haritası (Folium tabanlı)
- [ ] Conjunction tarama paralelleştirme (performans)
- [ ] Unit test coverage %70+
- [ ] Dockerfile + Docker Compose desteği

### Orta Vade
- [ ] Gerçek teleskop görüntüleri ile CNN tabanlı tespit
- [ ] Hyperparameter tuning (Optuna/Bayesian)
- [ ] Manevra optimizasyonu (minimum yakıt kısıtlı)
- [ ] Multi-satellite kampanya planlama
- [ ] Web API (FastAPI) endpoint'leri

### Uzun Vade
- [ ] Gerçek zamanlı radar/teleskop veri akışı
- [ ] Federated learning ile çoklu istasyon entegrasyonu
- [ ] Kessler Sendromu risk simülasyonu
- [ ] Türkçe/İngilizce çoklu dil desteği
- [ ] Mobil uygulama

---

## 🤝 Katkı

Bu proje aktif geliştirme aşamasındadır ve katkılara açıktır!

1. Repo'yu fork'la
2. Feature branch oluştur (`git checkout -b feature/harika-ozellik`)
3. Değişikliklerini commit'le (`git commit -m 'feat: harika özellik ekle'`)
4. Branch'i push'la (`git push origin feature/harika-ozellik`)
5. Pull Request aç

### Conventional Commits
Commit mesajları [Conventional Commits](https://www.conventionalcommits.org/) standardında:
- `feat:` yeni özellik
- `fix:` hata düzeltme
- `docs:` dokümantasyon
- `refactor:` yeniden düzenleme
- `test:` test ekleme/güncelleme
- `chore:` build/config

---

## 📜 Lisans

Bu proje **MIT Lisansı** altında dağıtılmaktadır. Detaylar için [LICENSE](LICENSE) dosyasına bakın.

---

## 🙏 Teşekkürler

- **Türkiye Uzay Ajansı (TUA)** — Hackathon 2026 imkanı
- **CelesTrak** — Halka açık TLE verisi
- **NASA** — Conjunction Assessment metodolojisi
- **scikit-learn / XGBoost / SHAP** — Açık kaynak ML araçları

---

## 📧 İletişim

Sorular, öneriler veya işbirliği için issue açabilir veya doğrudan iletişime geçebilirsiniz.

---

<div align="center">

**☾ ★ UZAY KALKAN**

*Türk uydularının uzaydaki koruyucusu*

Made with 💙 for Türkiye Uzay Ajansı

</div>
