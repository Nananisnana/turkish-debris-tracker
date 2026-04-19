"""OpenCV tabanlı uzay çöpü tespit modülü."""

import numpy as np
import cv2


def detect_debris_frame_diff(frame1, frame2, min_area=8, max_area=500):
    """İki ardışık frame arasındaki fark ile hareketli nesneleri tespit et.

    Args:
        frame1: İlk frame (gri tonlamalı)
        frame2: İkinci frame (gri tonlamalı)
        min_area: Minimum tespit alanı (piksel)
        max_area: Maksimum tespit alanı (piksel)

    Returns:
        dict: {
            "detections": [(x, y, w, h, area), ...],
            "diff_image": numpy array,
            "annotated_image": numpy array (BGR),
            "count": int,
        }
    """
    # Frame farkı
    diff = cv2.absdiff(frame1, frame2)

    # Eşikleme
    _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

    # Morfolojik işlemler (gürültü temizleme)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    thresh = cv2.dilate(thresh, kernel, iterations=1)

    # Kontur bulma
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Tespit edilen nesneleri filtrele
    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            detections.append((x, y, w, h, area))

    # Annotated görüntü oluştur (BGR)
    annotated = cv2.cvtColor(frame2, cv2.COLOR_GRAY2BGR)

    for x, y, w, h, area in detections:
        # Kırmızı daire
        cx, cy = x + w // 2, y + h // 2
        radius = max(w, h) + 10
        cv2.circle(annotated, (cx, cy), radius, (0, 0, 255), 2)

        # Etiket
        label = f"DEBRIS [{area:.0f}px]"
        cv2.putText(annotated, label, (cx - 40, cy - radius - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # Hedef çizgileri
        cv2.line(annotated, (cx - radius - 5, cy), (cx - radius + 5, cy), (0, 255, 255), 1)
        cv2.line(annotated, (cx + radius - 5, cy), (cx + radius + 5, cy), (0, 255, 255), 1)
        cv2.line(annotated, (cx, cy - radius - 5), (cx, cy - radius + 5), (0, 255, 255), 1)
        cv2.line(annotated, (cx, cy + radius - 5), (cx, cy + radius + 5), (0, 255, 255), 1)

    # Bilgi paneli
    cv2.putText(annotated, f"TESPIT: {len(detections)} nesne",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(annotated, "UZAY KALKAN - Gozlem Modu",
                (10, annotated.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 1)

    return {
        "detections": detections,
        "diff_image": thresh,
        "annotated_image": annotated,
        "count": len(detections),
    }


def detect_with_blob_detector(image):
    """SimpleBlobDetector ile parlak noktaları tespit et.

    Yıldız alanı üzerinde çöp tespiti için kullanılır.
    """
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 100
    params.maxThreshold = 255
    params.filterByArea = True
    params.minArea = 10
    params.maxArea = 300
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(image)

    # Annotated görüntü
    annotated = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    annotated = cv2.drawKeypoints(
        annotated, keypoints, np.array([]),
        (0, 0, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )

    return {
        "keypoints": [(int(kp.pt[0]), int(kp.pt[1]), kp.size) for kp in keypoints],
        "annotated_image": annotated,
        "count": len(keypoints),
    }
