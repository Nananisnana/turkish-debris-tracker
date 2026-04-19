"""sgp4 yörünge propagasyon wrapper."""

import numpy as np
from datetime import datetime, timedelta
from astropy.time import Time


def propagate(satrec, dt):
    """Tek bir zaman noktasında uydu pozisyonunu hesapla.

    Args:
        satrec: sgp4 Satrec nesnesi
        dt: datetime nesnesi

    Returns:
        (position_km, velocity_km_s) tuple veya hata durumunda (None, None)
    """
    t = Time(dt, scale='utc')
    jd = t.jd1
    fr = t.jd2

    e, r, v = satrec.sgp4(jd, fr)
    if e != 0:
        return None, None
    return np.array(r), np.array(v)


def propagate_range(satrec, start_dt, end_dt, step_minutes=1.0):
    """Zaman aralığında uydu yörüngesini hesapla.

    Returns:
        dict: {
            'times': [datetime listesi],
            'positions': np.array (Nx3 km),
            'velocities': np.array (Nx3 km/s)
        }
    """
    times = []
    positions = []
    velocities = []

    current = start_dt
    step = timedelta(minutes=step_minutes)

    while current <= end_dt:
        pos, vel = propagate(satrec, current)
        if pos is not None:
            times.append(current)
            positions.append(pos)
            velocities.append(vel)
        current += step

    if not positions:
        return {"times": [], "positions": np.array([]), "velocities": np.array([])}

    return {
        "times": times,
        "positions": np.array(positions),
        "velocities": np.array(velocities),
    }


def eci_to_geodetic(pos_km):
    """ECI pozisyonunu (x,y,z) enlem, boylam, yüksekliğe dönüştür (basitleştirilmiş)."""
    x, y, z = pos_km
    r = np.sqrt(x**2 + y**2 + z**2)
    lat = np.degrees(np.arcsin(z / r))
    lon = np.degrees(np.arctan2(y, x))
    alt = r - 6371.0
    return lat, lon, alt


def get_orbital_period(satrec):
    """Yörünge periyodunu dakika cinsinden hesapla."""
    # no_kozai rad/min cinsinden
    if satrec.no_kozai > 0:
        return 2 * np.pi / satrec.no_kozai
    return 90.0  # varsayılan LEO periyodu
