"""Çarpışma analizi - yakın geçiş (conjunction) tespiti."""

import numpy as np
from datetime import datetime, timedelta
from orbital.propagator import propagate


def find_conjunctions(sat_satrec, debris_dict, start_dt, hours=24,
                      step_minutes=1.0, threshold_km=50.0):
    """Bir uydu ile tüm çöp parçaları arasındaki yakın geçişleri bul.

    Args:
        sat_satrec: Uydu Satrec nesnesi
        debris_dict: {debris_id: {"satrec": Satrec, ...}} sözlüğü
        start_dt: Başlangıç zamanı
        hours: Tarama penceresi (saat)
        step_minutes: Zaman adımı (dakika)
        threshold_km: Uyarı eşiği (km)

    Returns:
        Yakın geçiş listesi, her biri:
        {
            "debris_id": str,
            "min_distance_km": float,
            "tca": datetime,  # Time of Closest Approach
            "relative_velocity": float,  # km/s
            "sat_position": np.array,
            "debris_position": np.array,
        }
    """
    conjunctions = []
    end_dt = start_dt + timedelta(hours=hours)
    current = start_dt
    step = timedelta(minutes=step_minutes)

    # Önce uydu pozisyonlarını tüm zaman dilimi için hesapla
    sat_times = []
    sat_positions = []
    sat_velocities = []

    t = start_dt
    while t <= end_dt:
        pos, vel = propagate(sat_satrec, t)
        if pos is not None:
            sat_times.append(t)
            sat_positions.append(pos)
            sat_velocities.append(vel)
        t += step

    if not sat_positions:
        return []

    sat_positions = np.array(sat_positions)
    sat_velocities = np.array(sat_velocities)

    # Her çöp parçası için minimum mesafeyi bul
    for debris_id, debris_info in debris_dict.items():
        d_satrec = debris_info["satrec"]
        min_dist = float('inf')
        min_idx = 0

        for i, t in enumerate(sat_times):
            d_pos, d_vel = propagate(d_satrec, t)
            if d_pos is None:
                continue

            dist = np.linalg.norm(sat_positions[i] - d_pos)

            if dist < min_dist:
                min_dist = dist
                min_idx = i
                closest_d_pos = d_pos
                closest_d_vel = d_vel

        if min_dist < threshold_km:
            rel_vel = np.linalg.norm(sat_velocities[min_idx] - closest_d_vel)

            conjunctions.append({
                "debris_id": debris_id,
                "min_distance_km": min_dist,
                "tca": sat_times[min_idx],
                "relative_velocity": rel_vel,
                "sat_position": sat_positions[min_idx],
                "debris_position": closest_d_pos,
                "parent": debris_info.get("parent", "Bilinmiyor"),
                "size_cm": debris_info.get("size_cm", 10),
            })

    # Mesafeye göre sırala
    conjunctions.sort(key=lambda c: c["min_distance_km"])
    return conjunctions


def compute_collision_probability(miss_distance_km, object_size_m=1.0,
                                  position_uncertainty_km=1.0):
    """Basitleştirilmiş çarpışma olasılığı hesapla.

    Gaussian encounter model kullanır.
    """
    sigma = np.sqrt(position_uncertainty_km**2 + (object_size_m / 1000)**2)
    probability = np.exp(-miss_distance_km**2 / (2 * sigma**2))
    return min(probability, 1.0)


def risk_level(distance_km):
    """Mesafeye göre risk seviyesi belirle."""
    if distance_km < 5:
        return "danger"
    elif distance_km < 20:
        return "warning"
    else:
        return "safe"
