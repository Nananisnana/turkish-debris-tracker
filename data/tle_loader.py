"""TLE veri yükleyici - CelesTrak API + hardcoded fallback."""

import json
import os
from sgp4.api import Satrec, WGS72
from sgp4 import exporter


DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FALLBACK_FILE = os.path.join(DATA_DIR, "turkish_sats.json")


def load_tle_from_json():
    """Hardcoded JSON dosyasından TLE verilerini yükle."""
    with open(FALLBACK_FILE, "r", encoding="utf-8") as f:
        tle_data = json.load(f)

    satellites = {}
    for name, lines in tle_data.items():
        try:
            sat = Satrec.twoline2rv(lines["line1"], lines["line2"], WGS72)
            satellites[name] = sat
        except Exception:
            continue
    return satellites


def fetch_tle_from_celestrak(sat_name):
    """CelesTrak'tan TLE verisi çek (opsiyonel, fallback mevcut)."""
    try:
        import requests
        url = f"https://celestrak.org/NORAD/elements/gp.php?NAME={sat_name}&FORMAT=tle"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            lines = resp.text.strip().split("\n")
            if len(lines) >= 3:
                sat = Satrec.twoline2rv(lines[1].strip(), lines[2].strip(), WGS72)
                return sat
    except Exception:
        pass
    return None


def load_all_satellites(use_online=False):
    """Tüm Türk uydularını yükle.

    Args:
        use_online: True ise CelesTrak'tan güncellemeyi dene, başarısız olursa fallback.
    """
    satellites = load_tle_from_json()

    if use_online:
        for name in list(satellites.keys()):
            online_sat = fetch_tle_from_celestrak(name)
            if online_sat is not None:
                satellites[name] = online_sat

    return satellites
