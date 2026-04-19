"""Hohmann transfer manevra hesaplayıcı."""

import numpy as np
from config import MU, G0, ISP_THRUSTER, EARTH_RADIUS_KM


def hohmann_transfer(r1_km, r2_km):
    """Hohmann transfer manevrasını hesapla.

    Args:
        r1_km: Başlangıç yörünge yarıçapı (Dünya merkezinden, km)
        r2_km: Hedef yörünge yarıçapı (Dünya merkezinden, km)

    Returns:
        dict: Manevra detayları
    """
    # Mevcut ve hedef yörünge hızları
    v1_circular = np.sqrt(MU / r1_km)
    v2_circular = np.sqrt(MU / r2_km)

    # Transfer yörüngesi hızları
    v_transfer_perigee = np.sqrt(MU * (2 / r1_km - 2 / (r1_km + r2_km)))
    v_transfer_apogee = np.sqrt(MU * (2 / r2_km - 2 / (r1_km + r2_km)))

    # Delta-v değerleri
    delta_v1 = abs(v_transfer_perigee - v1_circular)
    delta_v2 = abs(v2_circular - v_transfer_apogee)
    total_delta_v = delta_v1 + delta_v2

    # Transfer süresi (yarım yörünge)
    a_transfer = (r1_km + r2_km) / 2
    transfer_time_s = np.pi * np.sqrt(a_transfer**3 / MU)
    transfer_time_min = transfer_time_s / 60

    return {
        "delta_v1_km_s": delta_v1,
        "delta_v2_km_s": delta_v2,
        "total_delta_v_km_s": total_delta_v,
        "total_delta_v_m_s": total_delta_v * 1000,
        "transfer_time_min": transfer_time_min,
        "transfer_time_hours": transfer_time_min / 60,
        "transfer_orbit_semi_major_km": a_transfer,
        "r1_km": r1_km,
        "r2_km": r2_km,
        "r1_alt_km": r1_km - EARTH_RADIUS_KM,
        "r2_alt_km": r2_km - EARTH_RADIUS_KM,
    }


def fuel_cost(delta_v_km_s, spacecraft_mass_kg=500, isp=ISP_THRUSTER):
    """Tsiolkovsky roket denklemi ile yakıt maliyetini hesapla.

    Args:
        delta_v_km_s: Toplam delta-v (km/s)
        spacecraft_mass_kg: Uzay aracı kütlesi (kg)
        isp: Spesifik itki (s)

    Returns:
        dict: Yakıt hesaplama detayları
    """
    ve = isp * G0  # Efektif egzoz hızı km/s
    mass_ratio = np.exp(delta_v_km_s / ve)
    fuel_mass_kg = spacecraft_mass_kg * (1 - 1 / mass_ratio)

    return {
        "fuel_mass_kg": fuel_mass_kg,
        "mass_ratio": mass_ratio,
        "exhaust_velocity_km_s": ve,
        "initial_mass_kg": spacecraft_mass_kg,
        "final_mass_kg": spacecraft_mass_kg - fuel_mass_kg,
    }


def compute_avoidance_maneuver(sat_altitude_km, avoidance_distance_km=10):
    """Çarpışmadan kaçınma manevrasını hesapla.

    Uyduyu mevcut yörüngesinden biraz daha yüksek/alçak bir yörüngeye taşır.

    Args:
        sat_altitude_km: Mevcut uydu yüksekliği (km)
        avoidance_distance_km: Kaçınma mesafesi (km)

    Returns:
        dict: Tam manevra planı
    """
    r_current = EARTH_RADIUS_KM + sat_altitude_km
    r_target = r_current + avoidance_distance_km

    # Hohmann transfer hesapla
    transfer = hohmann_transfer(r_current, r_target)

    # Yakıt maliyeti
    fuel = fuel_cost(transfer["total_delta_v_km_s"])

    # Geri dönüş manevrasını da hesapla
    return_transfer = hohmann_transfer(r_target, r_current)
    return_fuel = fuel_cost(return_transfer["total_delta_v_km_s"])

    return {
        "outbound": {
            "description": "Kaçınma Manevrasına Çıkış",
            "burn_1": {
                "delta_v_m_s": transfer["delta_v1_km_s"] * 1000,
                "direction": "Prograde" if avoidance_distance_km > 0 else "Retrograde",
                "location": "Perigee",
            },
            "coast_time_min": transfer["transfer_time_min"],
            "burn_2": {
                "delta_v_m_s": transfer["delta_v2_km_s"] * 1000,
                "direction": "Prograde" if avoidance_distance_km > 0 else "Retrograde",
                "location": "Apogee",
            },
            "total_delta_v_m_s": transfer["total_delta_v_m_s"],
            "fuel_kg": fuel["fuel_mass_kg"],
            "new_altitude_km": transfer["r2_alt_km"],
        },
        "return": {
            "description": "Orijinal Yörüngeye Dönüş",
            "total_delta_v_m_s": return_transfer["total_delta_v_m_s"],
            "fuel_kg": return_fuel["fuel_mass_kg"],
            "coast_time_min": return_transfer["transfer_time_min"],
        },
        "total": {
            "total_delta_v_m_s": transfer["total_delta_v_m_s"] + return_transfer["total_delta_v_m_s"],
            "total_fuel_kg": fuel["fuel_mass_kg"] + return_fuel["fuel_mass_kg"],
            "total_time_min": transfer["transfer_time_min"] + return_transfer["transfer_time_min"],
        },
    }
