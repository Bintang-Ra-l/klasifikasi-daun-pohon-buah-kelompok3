import csv
from datetime import datetime
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import joblib
import numpy as np
from praproses import cari_mask_dan_kotak, ekstrak_14_fitur

MODEL_PATH = Path("model/model_daun.joblib")
if not MODEL_PATH.exists():
    raise FileNotFoundError("File 'model/model_daun.joblib' belum ada! Jalankan 'python latih.py' dulu.")

paket_model = joblib.load(MODEL_PATH)
MODEL = paket_model["model"]
KELAS_LIST = paket_model["kelas"]
X_DATA = list(paket_model["X"])
Y_DATA = list(paket_model["y"])
META_V = paket_model.get("metadata_v", {"mean_v": 128.0, "std_v": 40.0})

AMBANG_YAKIN = 0.45
AMBANG_Z_DRIFT = 3.0

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "riwayat_prediksi.csv"

def catat_log(sumber, prediksi, keyakinan, latensi_ms, nilai_v, z_score, status_drift):
    file_baru = not LOG_FILE.exists()
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if file_baru:
            writer.writerow([
                "Waktu", "Sumber", "Prediksi", "Keyakinan (%)",
                "Latensi (ms)", "Kecerahan_V", "Z_Score", "Status_Drift"
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            sumber,
            prediksi,
            f"{keyakinan:.2f}",
            f"{latensi_ms:.2f}",
            f"{nilai_v:.2f}",
            f"{z_score:.2f}",
            status_drift
        ])

def jalankan_aplikasi():
    root = tk.Tk()
    root.title("Aplikasi Klasifikasi Daun Kampus - Kelompok 3")
    root.geometry("540x400")

    lbl_judul = tk.Label(root, text="Sistem Klasifikasi Jenis Pohon Buah (SVM RBF)", font=("Arial", 13, "bold"))
    lbl_judul.pack(pady=12)

    lbl_hasil = tk.Label(
        root,
        text="Pilih foto daun atau buka webcam live untuk deteksi otomatis",
        font=("Arial", 10),
        fg="#333",
        justify="center"
    )
    lbl_hasil.pack(pady=15)

    def prediksi_dari_frame(img_bgr, sumber_nama="Upload", simpan_log=True):
        t0 = time.perf_counter()
        fitur_1d = ekstrak_14_fitur(img_bgr)
        fitur = fitur_1d.reshape(1, -1)

        prob = MODEL.predict_proba(fitur)[0]
        idx = int(np.argmax(prob))
        skor_max = float(prob[idx])
        latensi_ms = (time.perf_counter() - t0) * 1000

        # Hitung Z-score kecerahan kanal V (indeks ke-2)
        nilai_v = float(fitur_1d[2])
        z_score = (nilai_v - META_V["mean_v"]) / META_V["std_v"]
        drift_terdeteksi = abs(z_score) > AMBANG_Z_DRIFT
        status_drift = "PERINGATAN DRIFT (|z|>3)" if drift_terdeteksi else "NORMAL"

        if skor_max < AMBANG_YAKIN:
            label_pred = f"TAK DIKETAHUI (Mirip {KELAS_LIST[idx]})"
            dikenal = False
        else:
            label_pred = f"DAUN {KELAS_LIST[idx].upper()}"
            dikenal = True

        if simpan_log:
            catat_log(sumber_nama, label_pred, skor_max * 100, latensi_ms, nilai_v, z_score, status_drift)

        return label_pred, skor_max * 100, latensi_ms, dikenal, nilai_v, z_score, drift_terdeteksi

    def pilih_file():
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if path:
            img = cv2.imread(path)
            nama_file = Path(path).name
            label_pred, persen, ms, dikenal, val_v, z_sc, is_drift = prediksi_dari_frame(
                img, sumber_nama=nama_file, simpan_log=True
            )
            warna_teks = "#b71c1c" if (not dikenal or is_drift) else "#0b6623"
            teks_drift = f"⚠️ DRIFT CAHAYA (z={z_sc:.2f})" if is_drift else f"Cahaya Normal (V={val_v:.1f}, z={z_sc:.2f})"

            lbl_hasil.config(
                text=(
                    f"Sumber: {nama_file}\n"
                    f"Prediksi: {label_pred}\n"
                    f"Keyakinan: {persen:.1f}%  |  Latensi: {ms:.2f} ms\n"
                    f"Status: {teks_drift}"
                ),
                fg=warna_teks,
                font=("Arial", 11, "bold")
            )

    def buka_kamera_realtime():
        global MODEL
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Webcam tidak terdeteksi!")
            return

        info_tombol = " | ".join([f"[{i+1}]={k}" for i, k in enumerate(KELAS_LIST)])
        waktu_log_terakhir = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tampilan = frame.copy()
            h_f, w_f, _ = frame.shape

            rx1, ry1 = int(w_f * 0.18), int(h_f * 0.12)
            rx2, ry2 = int(w_f * 0.82), int(h_f * 0.88)
            cv2.rectangle(tampilan, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)

            area_roi = frame[ry1:ry2, rx1:rx2]
            mask_roi, kotak = cari_mask_dan_kotak(area_roi)

            mask_kecil = cv2.resize(mask_roi, (120, 90))
            mask_bgr = cv2.cvtColor(mask_kecil, cv2.COLOR_GRAY2BGR)
            tampilan[10:100, w_f - 130:w_f - 10] = mask_bgr
            cv2.rectangle(tampilan, (w_f - 130, 10), (w_f - 10, 100), (255, 255, 255), 1)

            if kotak is not None:
                kx, ky, kw, kh = kotak
                rasio_luas = (kw * kh) / float((rx2 - rx1) * (ry2 - ry1))
                if rasio_luas < 0.96:
                    x, y, w, h = rx1 + kx, ry1 + ky, kw, kh

                    # Simpan log setiap 3 detik saat kamera mendeteksi daun
                    sekarang = time.time()
                    perlu_log = (sekarang - waktu_log_terakhir) >= 3.0
                    if perlu_log:
                        waktu_log_terakhir = sekarang

                    label_pred, persen, ms, dikenal, val_v, z_sc, is_drift = prediksi_dari_frame(
                        area_roi, sumber_nama="Webcam_Live", simpan_log=perlu_log
                    )

                    label_teks = f"{label_pred} ({persen:.1f}%)"
                    if is_drift:
                        label_teks += f" [DRIFT z={z_sc:.1f}]"

                    warna_box = (0, 0, 255) if is_drift else ((0, 220, 0) if dikenal else (0, 140, 255))
                    warna_bg = (0, 0, 180) if is_drift else ((0, 170, 0) if dikenal else (0, 100, 220))

                    cv2.rectangle(tampilan, (x, y), (x + w, y + h), warna_box, 3)
                    (tw, th), _ = cv2.getTextSize(label_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    y_teks_atas = min(h_f - th - 35, y + h + 5)
                    cv2.rectangle(tampilan, (x, y_teks_atas), (x + tw + 12, y_teks_atas + th + 10), warna_bg, -1)
                    cv2.putText(tampilan, label_teks, (x + 6, y_teks_atas + th + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.rectangle(tampilan, (0, h_f - 28), (w_f, h_f), (30, 30, 30), -1)
            cv2.putText(tampilan, f"Kalibrasi: {info_tombol} | ESC=Tutup", (10, h_f - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

            cv2.imshow("Deteksi Daun Real-Time", tampilan)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif ord('1') <= key <= ord('9'):
                idx_kelas = key - ord('1')
                if idx_kelas < len(KELAS_LIST):
                    X_DATA.append(ekstrak_14_fitur(area_roi))
                    Y_DATA.append(idx_kelas)
                    MODEL.fit(np.array(X_DATA), np.array(Y_DATA))
                    joblib.dump({
                        "model": MODEL,
                        "kelas": KELAS_LIST,
                        "X": np.array(X_DATA),
                        "y": np.array(Y_DATA),
                        "metadata_v": META_V
                    }, MODEL_PATH)
                    print(f"[KALIBRASI] 1 sampel webcam '{KELAS_LIST[idx_kelas]}' ditambahkan & SVM diperbarui!")

        cap.release()
        cv2.destroyAllWindows()

    btn_file = tk.Button(root, text="1. Unggah Foto Daun", command=pilih_file, width=30, height=2, bg="#1976D2", fg="white", font=("Arial", 10, "bold"))
    btn_file.pack(pady=8)

    btn_cam = tk.Button(root, text="2. Buka Kamera Deteksi Live", command=buka_kamera_realtime, width=30, height=2, bg="#2E7D32", fg="white", font=("Arial", 10, "bold"))
    btn_cam.pack(pady=8)

    lbl_info_log = tk.Label(root, text="Log otomatis tersimpan di: logs/riwayat_prediksi.csv", font=("Arial", 8), fg="#666")
    lbl_info_log.pack(side="bottom", pady=8)

    root.mainloop()

if __name__ == "__main__":
    jalankan_aplikasi()