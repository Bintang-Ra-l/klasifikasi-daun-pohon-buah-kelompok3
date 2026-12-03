import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def cari_mask_dan_kotak(img_bgr):
    """Segmentasi warna hijau/merah/cokelat daun vs latar terang/putih."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # Kertas putih punya Saturasi rendah (S < 45) dan Value tinggi (V > 130).
    # Daun punya Saturasi lebih tinggi atau Value lebih gelap dari kertas.
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = np.where((s > 40) | (v < 140), 255, 0).astype(np.uint8)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask, None

    cnt = max(contours, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 2500:
        return mask, None

    return mask, cv2.boundingRect(cnt)

def ekstrak_14_fitur(img_bgr):
    mask_awal, kotak = cari_mask_dan_kotak(img_bgr)
    
    # Samakan cropping baik saat latih maupun kamera!
    if kotak is not None:
        x, y, w, h = kotak
        pad = 10
        y1, y2 = max(0, y - pad), min(img_bgr.shape[0], y + h + pad)
        x1, x2 = max(0, x - pad), min(img_bgr.shape[1], x + w + pad)
        img_bgr = img_bgr[y1:y2, x1:x2]
        mask = mask_awal[y1:y2, x1:x2]
    else:
        mask = mask_awal

    img = cv2.resize(img_bgr, (256, 256))
    mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 6 Fitur Warna HSV (Hanya piksel di dalam mask daun)
    mean_hsv, std_hsv = cv2.meanStdDev(hsv, mask=mask)
    fitur_warna = np.concatenate([mean_hsv.flatten(), std_hsv.flatten()])

    # 4 Fitur Morfologi Bentuk
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        _, _, w, h = cv2.boundingRect(cnt)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))

        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-6)
        aspect_ratio = float(w) / (h + 1e-6)
        solidity = float(area) / (hull_area + 1e-6)
        extent = float(area) / (w * h + 1e-6)
    else:
        circularity = aspect_ratio = solidity = extent = 0.0
    fitur_bentuk = np.array([circularity, aspect_ratio, solidity, extent])

    # 4 Fitur Tekstur GLCM (Latar belakang dibuat putih seragam 255 agar tidak bias)
    gray_bersih = np.where(mask > 0, gray, 255).astype(np.uint8)
    glcm = graycomatrix(gray_bersih, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    fitur_tekstur = np.array([contrast, energy, homogeneity, correlation])

    return np.concatenate([fitur_warna, fitur_bentuk, fitur_tekstur])