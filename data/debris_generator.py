"""Sentetik uzay çöpü TLE üretici."""

import numpy as np
from sgp4.api import Satrec, WGS72
from datetime import datetime


def generate_debris(satellites, num_debris=500, seed=42):
    """Türk uydularının yörüngelerine yakın sentetik çöp parçaları üret.

    Her çöp parçası, rastgele bir Türk uydusunun yörünge elementlerinin
    hafif perturbe edilmiş versiyonudur.

    Returns:
        dict: {debris_id: Satrec} sözlüğü
    """
    rng = np.random.RandomState(seed)
    debris = {}
    sat_names = list(satellites.keys())

    for i in range(num_debris):
        # Rastgele bir uydu seç ve onun yörüngesine yakın çöp üret
        parent_name = sat_names[rng.randint(0, len(sat_names))]
        parent = satellites[parent_name]

        # Yörünge elementlerini perturbe et
        # %10'u çok yakın geçiş yaratacak (demo için)
        close_approach = (i % 10 == 0)
        scale = 0.1 if close_approach else 1.0

        inclo = parent.inclo + rng.normal(0, 0.002 * scale)   # Çok küçük eğim farkı
        nodeo = parent.nodeo + rng.normal(0, 0.005 * scale)   # Çok küçük RAAN farkı
        ecco = abs(parent.ecco + rng.normal(0, 0.0005 * scale))
        ecco = min(ecco, 0.1)
        argpo = parent.argpo + rng.normal(0, 0.01 * scale)
        mo = parent.mo + rng.normal(0, 0.05 if close_approach else 0.5)  # Yakın mean anomaly
        no_kozai = parent.no_kozai * (1 + rng.normal(0, 0.0002 * scale))

        # Yeni Satrec nesnesi oluştur
        sat = Satrec()
        sat.sgp4init(
            WGS72,
            'i',                    # afspc mode
            90000 + i,              # satnum (sahte NORAD ID)
            parent.jdsatepoch + parent.jdsatepochF - 2433281.5,  # epoch (days since 1949)
            parent.bstar * rng.uniform(0.5, 2.0),  # bstar (drag)
            0.0,                    # ndot
            0.0,                    # nddot
            ecco,
            argpo,
            inclo,
            mo,
            no_kozai,
            nodeo,
        )

        debris_id = f"DEBRIS-{i+1:04d}"
        debris[debris_id] = {
            "satrec": sat,
            "parent": parent_name,
            "size_cm": rng.uniform(1, 50),  # Tahmini boyut
        }

    return debris
