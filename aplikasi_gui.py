import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import joblib
import numpy as np
from praproses import ekstrak_14_fitur, cari_mask_dan_kotak

MODEL_PATH = Path("model/model_daun.joblib")
if not MODEL_PATH.exists():
    raise FileNotFoundError("File 'model/model_daun.joblib' belum ada! Jalankan 'python latih.py' dulu.")

paket_model = joblib.load(MODEL_PATH)
MODEL = paket_model["model"]
KELAS_LIST = paket_model["kelas"]
X_DATA = list(paket_model["X"])
Y_DATA = list(paket_model["y"])

# Ambang keyakinan 45% (lebih realistis untuk 3-5 kelas)
AMBANG_YAKIN = 0.45

def jalankan_aplikasi():
    root = tk.Tk()
    root.title("Aplikasi Klasifikasi Daun Kampus - Kelompok 2")
    root.geometry("480x350")

    lbl_judul = tk.Label(root, text="Sistem Pengenalan Pola Jenis Daun", font=("Arial", 14, "bold"))
    lbl_judul.pack(pady=12)

    lbl_hasil = tk.Label(root, text="Pilih foto daun atau buka webcam live untuk deteksi otomatis", font=("Arial", 10), fg="#333")
    lbl_hasil.pack(pady=15)

    def prediksi_dari_frame(img_bgr):
        t0 = time.perf_counter()
        fitur = ekstrak_14_fitur(img_bgr).reshape(1, -1)
        prob = MODEL.predict_proba(fitur)[0]
        idx = int(np.argmax(prob))
        skor_max = float(prob[idx])
        latensi_ms = (time.perf_counter() - t0) * 1000

        if skor_max < AMBANG_YAKIN:
            return f"TAK DIKETAHUI (Mirip {KELAS_LIST[idx]})", skor_max * 100, latensi_ms, False

        return f"DAUN {KELAS_LIST[idx].upper()}", skor_max * 100, latensi_ms, True

    def pilih_file():
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if path:
            img = cv2.imread(path)
            label_pred, persen, ms, dikenal = prediksi_dari_frame(img)
            warna_teks = "#0b6623" if dikenal else "#b71c1c"
            lbl_hasil.config(
                text=f"Sumber: {Path(path).name}\nPrediksi: {label_pred}\nKeyakinan: {persen:.1f}%  |  Latensi: {ms:.2f} ms",
                fg=warna_teks, font=("Arial", 12, "bold")
            )

    def buka_kamera_realtime():
        global MODEL
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Webcam tidak terdeteksi!")
            return

        # Buat petunjuk tombol kalibrasi webcam (angka 1, 2, 3, dst.)
        info_tombol = " | ".join([f"[{i+1}]={k}" for i, k in enumerate(KELAS_LIST)])

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tampilan = frame.copy()
            h_f, w_f, _ = frame.shape

            # Kotak fokus tengah (ROI)
            rx1, ry1 = int(w_f * 0.18), int(h_f * 0.12)
            rx2, ry2 = int(w_f * 0.82), int(h_f * 0.88)
            cv2.rectangle(tampilan, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)

            area_roi = frame[ry1:ry2, rx1:rx2]
            mask_roi, kotak = cari_mask_dan_kotak(area_roi)

            # Tampilkan pratinjau kecil potongan daun (hitam-putih) di pojok kanan atas
            # supaya kamu bisa lihat apakah kamera menangkap bentuk daun dengan bersih!
            mask_kecil = cv2.resize(mask_roi, (120, 90))
            mask_bgr = cv2.cvtColor(mask_kecil, cv2.COLOR_GRAY2BGR)
            tampilan[10:100, w_f - 130:w_f - 10] = mask_bgr
            cv2.rectangle(tampilan, (w_f - 130, 10), (w_f - 10, 100), (255, 255, 255), 1)

            if kotak is not None:
                kx, ky, kw, kh = kotak
                rasio_luas = (kw * kh) / float((rx2 - rx1) * (ry2 - ry1))
                if rasio_luas < 0.96:
                    x, y, w, h = rx1 + kx, ry1 + ky, kw, kh
                    label_pred, persen, ms, dikenal = prediksi_dari_frame(area_roi)
                    label_teks = f"{label_pred} ({persen:.1f}%)"

                    warna_box = (0, 220, 0) if dikenal else (0, 140, 255)
                    warna_bg = (0, 170, 0) if dikenal else (0, 100, 220)

                    cv2.rectangle(tampilan, (x, y), (x + w, y + h), warna_box, 3)
                    (tw, th), _ = cv2.getTextSize(label_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
                    y_teks_atas = min(h_f - th - 35, y + h + 5)
                    cv2.rectangle(tampilan, (x, y_teks_atas), (x + tw + 12, y_teks_atas + th + 10), warna_bg, -1)
                    cv2.putText(tampilan, label_teks, (x + 6, y_teks_atas + th + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            # Baris petunjuk kalibrasi webcam di bagian bawah layar
            cv2.rectangle(tampilan, (0, h_f - 28), (w_f, h_f), (30, 30, 30), -1)
            cv2.putText(tampilan, f"Rekam webcam: {info_tombol} | ESC=Tutup", (10, h_f - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow("Deteksi Daun Real-Time", tampilan)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            # Fitur Kalibrasi Instan: tekan angka 1, 2, 3, ... untuk menambah sampel warna webcam
            elif ord('1') <= key <= ord('9'):
                idx_kelas = key - ord('1')
                if idx_kelas < len(KELAS_LIST):
                    X_DATA.append(ekstrak_14_fitur(area_roi))
                    Y_DATA.append(idx_kelas)
                    MODEL.fit(np.array(X_DATA), np.array(Y_DATA))
                    joblib.dump({"model": MODEL, "kelas": KELAS_LIST, "X": np.array(X_DATA), "y": np.array(Y_DATA)}, MODEL_PATH)
                    print(f"[KALIBRASI] 1 sampel webcam '{KELAS_LIST[idx_kelas]}' ditambahkan & model diperbarui!")

        cap.release()
        cv2.destroyAllWindows()

    btn_file = tk.Button(root, text="1. Unggah Foto Daun", command=pilih_file, width=28, height=2, bg="#1976D2", fg="white", font=("Arial", 10, "bold"))
    btn_file.pack(pady=8)

    btn_cam = tk.Button(root, text="2. Buka Kamera Deteksi Live", command=buka_kamera_realtime, width=28, height=2, bg="#2E7D32", fg="white", font=("Arial", 10, "bold"))
    btn_cam.pack(pady=8)

    root.mainloop()

if __name__ == "__main__":
    jalankan_aplikasi()