"""Sentetik yıldız alanı ve uzay çöpü görüntü üreteci."""

import numpy as np
import cv2


def generate_starfield(width=1024, height=1024, num_stars=1500, seed=42):
    """Sentetik yıldız alanı arka planı üret.

    Returns:
        numpy array: uint8 gri tonlamalı görüntü
    """
    rng = np.random.RandomState(seed)
    img = np.zeros((height, width), dtype=np.uint8)

    # Rastgele yıldız pozisyonları ve parlaklıkları
    star_x = rng.randint(0, width, num_stars)
    star_y = rng.randint(0, height, num_stars)

    # Parlaklık dağılımı (çoğu sönük, birkaç parlak)
    brightness = rng.exponential(30, num_stars).clip(10, 255).astype(np.uint8)

    for x, y, b in zip(star_x, star_y, brightness):
        img[y, x] = b

    # Hafif Gaussian blur ile PSF simülasyonu
    img = cv2.GaussianBlur(img, (3, 3), 0.8)

    # Hafif arka plan gürültüsü
    noise = rng.normal(2, 1.5, (height, width)).clip(0, 10).astype(np.uint8)
    img = cv2.add(img, noise)

    return img


def add_debris_to_frame(starfield, frame_idx, num_debris=5, seed=42):
    """Yıldız alanına hareketli çöp noktaları ekle.

    Args:
        starfield: Arka plan yıldız alanı görüntüsü
        frame_idx: Frame numarası (hareket için)
        num_debris: Çöp parça sayısı
        seed: Random seed

    Returns:
        (görüntü, çöp_pozisyonları) tuple
    """
    rng = np.random.RandomState(seed)
    img = starfield.copy()
    h, w = img.shape

    debris_positions = []

    for i in range(num_debris):
        # Her çöp parçasının başlangıç pozisyonu ve hızı
        start_x = rng.randint(100, w - 200)
        start_y = rng.randint(100, h - 200)
        vx = rng.uniform(3, 12) * (1 if rng.rand() > 0.5 else -1)
        vy = rng.uniform(2, 8) * (1 if rng.rand() > 0.5 else -1)

        # Frame'e göre pozisyon
        x = int(start_x + vx * frame_idx) % w
        y = int(start_y + vy * frame_idx) % h

        # Çöp parçası daha parlak ve biraz daha büyük
        brightness = rng.randint(180, 255)
        size = rng.randint(2, 5)

        cv2.circle(img, (x, y), size, int(brightness), -1)

        # Hareket izi (streak)
        trail_x = int(x - vx * 0.5)
        trail_y = int(y - vy * 0.5)
        cv2.line(img, (trail_x, trail_y), (x, y), int(brightness * 0.6), 1)

        debris_positions.append((x, y, size))

    return img, debris_positions


def generate_frame_sequence(num_frames=8, num_debris=6, seed=42):
    """Çoklu frame sekansı üret.

    Returns:
        list of (frame, debris_positions) tuple
    """
    base_starfield = generate_starfield(seed=seed)
    frames = []

    for i in range(num_frames):
        frame, positions = add_debris_to_frame(
            base_starfield, frame_idx=i, num_debris=num_debris, seed=seed
        )
        frames.append((frame, positions))

    return frames
