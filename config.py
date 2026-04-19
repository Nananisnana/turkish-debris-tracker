"""UZAY KALKAN - Merkezi konfigürasyon dosyası."""

# Türk Bayrağı Teması
RED = "#E30A17"
WHITE = "#FFFFFF"
BG_DARK = "#0a0a2e"
BG_CARD = "#111144"
ACCENT = "#1a1a5e"

# Fiziksel Sabitler
EARTH_RADIUS_KM = 6371.0
MU = 398600.4418  # km^3/s^2 - Standart yerçekimi parametresi
G0 = 9.80665e-3   # km/s^2 - Yerçekimi ivmesi
ISP_THRUSTER = 300  # s - Tipik itici Isp değeri

# Türk Uyduları Katalogu
TURKISH_SATELLITES = {
    "TURKSAT 5A": {"norad_id": 47306, "type": "İletişim", "orbit": "GEO", "launch": "2021-01-08"},
    "TURKSAT 5B": {"norad_id": 50212, "type": "İletişim", "orbit": "GEO", "launch": "2021-12-19"},
    "TURKSAT 6A": {"norad_id": 60233, "type": "İletişim", "orbit": "GEO", "launch": "2024-07-09"},
    "GOKTURK-1A": {"norad_id": 41875, "type": "Gözlem", "orbit": "LEO", "launch": "2016-12-05"},
    "GOKTURK-2": {"norad_id": 39030, "type": "Gözlem", "orbit": "LEO", "launch": "2012-12-18"},
    "IMECE": {"norad_id": 56178, "type": "Gözlem", "orbit": "LEO", "launch": "2023-04-15"},
    "RASAT": {"norad_id": 37791, "type": "Gözlem", "orbit": "LEO", "launch": "2011-08-17"},
    "TURKSAT 1B": {"norad_id": 23200, "type": "İletişim", "orbit": "GEO", "launch": "1994-08-11"},
    "TURKSAT 1C": {"norad_id": 23949, "type": "İletişim", "orbit": "GEO", "launch": "1996-07-10"},
    "TURKSAT 2A": {"norad_id": 26666, "type": "İletişim", "orbit": "GEO", "launch": "2001-01-10"},
    "TURKSAT 3A": {"norad_id": 33056, "type": "İletişim", "orbit": "GEO", "launch": "2008-06-13"},
    "TURKSAT 3USAT": {"norad_id": 39152, "type": "Deneysel", "orbit": "LEO", "launch": "2013-04-26"},
    "TURKSAT 4A": {"norad_id": 39522, "type": "İletişim", "orbit": "GEO", "launch": "2014-02-15"},
    "TURKSAT 4B": {"norad_id": 40984, "type": "İletişim", "orbit": "GEO", "launch": "2015-10-16"},
}

# Uydu renkleri (3D görselleştirme için)
SAT_COLORS = {
    "TURKSAT 5A": "#00ffcc",
    "TURKSAT 5B": "#00ccff",
    "TURKSAT 6A": "#ffcc00",
    "GOKTURK-1A": "#ff6600",
    "GOKTURK-2": "#ff3366",
    "IMECE": "#66ff33",
    "RASAT": "#cc66ff",
    "TURKSAT 1B": "#668899",
    "TURKSAT 1C": "#778899",
    "TURKSAT 2A": "#889988",
    "TURKSAT 3A": "#998877",
    "TURKSAT 3USAT": "#ff9966",
    "TURKSAT 4A": "#6699cc",
    "TURKSAT 4B": "#99cc66",
}

# Çarpışma eşikleri
COLLISION_THRESHOLD_KM = 50.0       # Yakın geçiş uyarı eşiği
COLLISION_CRITICAL_KM = 10.0        # Kritik uyarı eşiği
COLLISION_DANGER_KM = 5.0           # Tehlike eşiği

# Sentetik çöp ayarları
NUM_DEBRIS = 500
DEBRIS_COLOR = RED
