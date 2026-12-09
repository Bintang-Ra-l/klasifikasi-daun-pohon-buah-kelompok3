from copy import deepcopy
from pathlib import Path
import time
import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from praproses import ekstrak_14_fitur

MODEL_PATH = Path("model/model_daun.joblib")
DATASET_DIR = Path("dataset")
HASIL_DIR = Path("logs")
HASIL_DIR.mkdir(exist_ok=True)


def ukur_memori_rss_mb():
    """Mengukur penggunaan memori fisik (RSS) proses Python saat ini di Windows/Linux."""
    try:
        import os
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except ImportError:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 * 1024)
        return 0.0


def redupkan_citra(img_bgr, faktor=0.55):
    """Simulasi penurunan kecerahan piksel sebesar 40-50% (faktor 0.50 - 0.60)."""
    return np.clip(img_bgr.astype(np.float32) * faktor, 0, 255).astype(np.uint8)


def jalankan_pengujian():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("File 'model/model_daun.joblib' belum ada! Jalankan 'python latih.py' dulu.")

    paket = joblib.load(MODEL_PATH)
    model_statis = paket["model"]
    kelas_list = paket["kelas"]
    meta_v = paket.get("metadata_v", {"mean_v": 128.0, "std_v": 40.0})

    # Muat seluruh citra mentah dari dataset untuk pengujian menyeluruh
    semua_path, semua_label = [], []
    for idx, nama_kelas in enumerate(kelas_list):
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in (DATASET_DIR / nama_kelas).glob(ext):
                semua_path.append(p)
                semua_label.append(idx)

    if len(semua_path) < 10:
        raise RuntimeError("Dataset terlalu sedikit untuk pengujian!")

    semua_label = np.array(semua_label)
    _, idx_uji = train_test_split(
        np.arange(len(semua_path)),
        test_size=0.2,
        stratify=semua_label,
        random_state=42,
    )

    path_uji = [semua_path[i] for i in idx_uji]
    y_uji = semua_label[idx_uji]

    # Bagi data uji menjadi 2 aliran terpisah (50% evaluasi normal/adaptasi, 50% uji akhir drift)
    mid = len(path_uji) // 2
    path_aliran_update, y_aliran_update = path_uji[:mid], y_uji[:mid]
    path_uji_akhir, y_uji_akhir = path_uji[mid:], y_uji[mid:]

    laporan = []
    def catat(teks=""):
        print(teks)
        laporan.append(teks)

    catat("=" * 65)
    catat("LAPORAN PENGUJIAN KUALITAS, LATENSI, DRIFT & ADAPTASI")
    catat("=" * 65)

    # ---------------------------------------------------------
    # 1. PENGUKURAN UKURAN MODEL, MEMORI RSS & LATENSI p50/p95
    # ---------------------------------------------------------
    ukuran_kb = MODEL_PATH.stat().st_size / 1024.0
    latensi_list = []
    fitur_uji_normal = []

    for p in path_uji:
        img = cv2.imread(str(p))
        t0 = time.perf_counter()
        fitur = ekstrak_14_fitur(img).reshape(1, -1)
        _ = model_statis.predict(fitur)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latensi_list.append(dt_ms)
        fitur_uji_normal.append(fitur[0])

    fitur_uji_normal = np.array(fitur_uji_normal)
    p50 = float(np.percentile(latensi_list, 50))
    p95 = float(np.percentile(latensi_list, 95))
    rss_mb = ukur_memori_rss_mb()

    catat("\n[1] KELAYAKAN PERANGKAT TARGET (WINDOWS / RAM 8 GB)")
    catat(f"  - Ukuran Artefak Model : {ukuran_kb:.2f} KB ({ukuran_kb/1024:.2f} MB)")
    catat(f"  - Latensi Inferensi p50: {p50:.2f} ms")
    catat(f"  - Latensi Inferensi p95: {p95:.2f} ms")
    catat(f"  - Memori RSS Puncak    : {rss_mb:.2f} MB")

    # ---------------------------------------------------------
    # 2. PENGUJIAN ROUND-TRIP (KESESUAIAN PIPELINE LATIH VS GUI)
    # ---------------------------------------------------------
    pred_batch = model_statis.predict(fitur_uji_normal)
    pred_satu_persatu = []
    for p in path_uji:
        img = cv2.imread(str(p))
        # Simulasi persis alur di aplikasi_gui.py
        prob = model_statis.predict_proba(ekstrak_14_fitur(img).reshape(1, -1))[0]
        pred_satu_persatu.append(int(np.argmax(prob)))

    cocok_roundtrip = np.mean(pred_batch == np.array(pred_satu_persatu)) * 100.0
    catat("\n[2] UJI KONSISTENSI ROUND-TRIP (EKSPERIMEN VS GUI)")
    catat(f"  - Total Sampel Diuji   : {len(path_uji)} citra")
    catat(f"  - Tingkat Kesesuaian   : {cocok_roundtrip:.2f}%")

    # ---------------------------------------------------------
    # 3. SIMULASI DRIFT PENCAHAYAAN (-45% INTENSITAS PIKSEL)
    # ---------------------------------------------------------
    X_drift_update, z_update = [], []
    for p in path_aliran_update:
        img_redup = redupkan_citra(cv2.imread(str(p)), faktor=0.55)
        f_redup = ekstrak_14_fitur(img_redup)
        X_drift_update.append(f_redup)
        z_val = (f_redup[2] - meta_v["mean_v"]) / meta_v["std_v"]
        z_update.append(z_val)

    X_drift_akhir, z_akhir = [], []
    for p in path_uji_akhir:
        img_redup = redupkan_citra(cv2.imread(str(p)), faktor=0.55)
        f_redup = ekstrak_14_fitur(img_redup)
        X_drift_akhir.append(f_redup)
        z_val = (f_redup[2] - meta_v["mean_v"]) / meta_v["std_v"]
        z_akhir.append(z_val)

    X_drift_update = np.array(X_drift_update)
    X_drift_akhir = np.array(X_drift_akhir)
    semua_z = np.concatenate([z_update, z_akhir])
    persen_peringatan = np.mean(np.abs(semua_z) > 3.0) * 100.0

    # Performa normal vs performa terkena drift (sebelum adaptasi)
    X_normal_akhir = fitur_uji_normal[mid:]
    f1_normal = f1_score(y_uji_akhir, model_statis.predict(X_normal_akhir), average="macro") * 100.0
    acc_normal = accuracy_score(y_uji_akhir, model_statis.predict(X_normal_akhir)) * 100.0

    pred_statis_drift = model_statis.predict(X_drift_akhir)
    f1_statis_drift = f1_score(y_uji_akhir, pred_statis_drift, average="macro") * 100.0
    acc_statis_drift = accuracy_score(y_uji_akhir, pred_statis_drift) * 100.0

    catat("\n[3] SIMULASI DRIFT PENCAHAYAAN (REDUKSI KECERAHAN 45%)")
    catat(f"  - Rata-rata V Normal   : {meta_v['mean_v']:.2f} (Std={meta_v['std_v']:.2f})")
    catat(f"  - Rata-rata Z-Score    : {np.mean(semua_z):.2f} (Min={np.min(semua_z):.2f}, Max={np.max(semua_z):.2f})")
    catat(f"  - Peringatan |z| > 3   : {persen_peringatan:.1f}% citra terdeteksi drift")
    catat(f"  - Performa Normal      : Akurasi = {acc_normal:.2f}% | Macro F1 = {f1_normal:.2f}%")
    catat(f"  - Performa saat Drift  : Akurasi = {acc_statis_drift:.2f}% | Macro F1 = {f1_statis_drift:.2f}%")

    # ---------------------------------------------------------
    # 4. EVALUASI ADAPTASI MODEL (RETRAIN DENGAN DATA REDUP)
    # ---------------------------------------------------------
    X_latih_awal = np.array(paket["X"])
    y_latih_awal = np.array(paket["y"])

    # Gabungkan data latih awal + aliran data redup berlabel
    X_adaptif = np.vstack([X_latih_awal, X_drift_update])
    y_adaptif = np.concatenate([y_latih_awal, y_aliran_update])

    model_adaptif = deepcopy(model_statis)
    model_adaptif.fit(X_adaptif, y_adaptif)

    pred_adaptif_drift = model_adaptif.predict(X_drift_akhir)
    f1_adaptif_drift = f1_score(y_uji_akhir, pred_adaptif_drift, average="macro") * 100.0
    acc_adaptif_drift = accuracy_score(y_uji_akhir, pred_adaptif_drift) * 100.0

    catat("\n[4] EVALUASI ADAPTASI MODEL PADA ALIRAN DRIFT BERIKUTNYA")
    catat(f"  - Model Statis (Tanpa Adaptasi) : Akurasi = {acc_statis_drift:.2f}% | Macro F1 = {f1_statis_drift:.2f}%")
    catat(f"  - Model Adaptif (Setelah Update): Akurasi = {acc_adaptif_drift:.2f}% | Macro F1 = {f1_adaptif_drift:.2f}%")
    catat(f"  - Peningkatan Macro F1-Score    : {f1_adaptif_drift - f1_statis_drift:+.2f}%")
    catat("=" * 65)

    out_txt = HASIL_DIR / "hasil_uji_kelayakan_drift.txt"
    out_txt.write_text("\n".join(laporan), encoding="utf-8")
    print(f"\n[SELESAI] Laporan otomatis tersimpan di: {out_txt}")


if __name__ == "__main__":
    jalankan_pengujian()