import csv
from datetime import datetime
from pathlib import Path
import shutil
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import joblib
import numpy as np
from PIL import Image, ImageGrab
from praproses import cari_mask_dan_kotak, ekstrak_14_fitur
from latih import jalankan_pelatihan

MODEL_PATH = Path("model/model_daun.joblib")
DATASET_DIR = Path("dataset")
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "riwayat_prediksi.csv"
CLIPBOARD_TEMP = LOG_DIR / "clipboard_temp.png"

AMBANG_YAKIN = 0.60
AMBANG_Z_DRIFT = 1.5


def muat_paket_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "File 'model/model_daun.joblib' belum ada! Jalankan 'python latih.py' terlebih dahulu."
        )
    paket = joblib.load(MODEL_PATH)
    return (
        paket["model"],
        paket["kelas"],
        list(paket["X"]),
        list(paket["y"]),
        paket.get("metadata_v", {"mean_v": 128.0, "std_v": 40.0}),
        paket.get("profil_ood", None),
    )


MODEL, KELAS_LIST, X_DATA, Y_DATA, META_V, PROFIL_OOD = muat_paket_model()


def cek_di_luar_kelas(fitur_1d):
    """Mengembalikan (apakah_asing, jarak_min, ambang_jarak) berdasarkan distribusi 6 kelas utama."""
    if PROFIL_OOD is None or not PROFIL_OOD.get("pusat_kelas"):
        return False, 0.0, 999.0
    scaler = PROFIL_OOD["scaler"]
    ambang = float(PROFIL_OOD["ambang_jarak"])
    f_norm = scaler.transform(fitur_1d.reshape(1, -1))[0]
    jarak_semua = [
        float(np.linalg.norm(f_norm - pusat))
        for pusat in PROFIL_OOD["pusat_kelas"].values()
    ]
    jarak_min = min(jarak_semua)
    return jarak_min > ambang, jarak_min, ambang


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


def bgr_ke_photoimage(img_bgr, max_w=220, max_h=190):
    h, w = img_bgr.shape[:2]
    skala = min(max_w / max(w, 1), max_h / max(h, 1))
    nw, nh = max(1, int(w * skala)), max(1, int(h * skala))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        return None
    return tk.PhotoImage(data=buf.tobytes())


def jalankan_aplikasi():
    root = tk.Tk()
    root.title("Klasifikasi Daun Pohon Buah - Kelompok 3")
    root.geometry("980x680")
    root.minsize(920, 640)

    style = ttk.Style()
    if "vista" in style.theme_names():
        style.theme_use("vista")
    else:
        style.theme_use("clam")

    state = {
        "path_file_aktif": None,
        "photo_asli": None,
        "photo_mask": None,
        "sedang_training": False,
    }

    # --- BARIS ATAS: JUDUL & TOMBOL AKSI UTAMA ---
    frame_atas = ttk.Frame(root, padding=(12, 10, 12, 6))
    frame_atas.pack(fill="x")

    ttk.Label(
        frame_atas,
        text="Klasifikasi Daun Pohon Buah (SVM RBF + Deteksi Tak Diketahui)",
        font=("Segoe UI", 12, "bold"),
    ).pack(side="left")

    lbl_info_model = ttk.Label(
        frame_atas,
        text=f"Kelas: {len(KELAS_LIST)} | Data Latih: {len(X_DATA)} citra",
        font=("Segoe UI", 9),
        foreground="#555555",
    )
    lbl_info_model.pack(side="right")

    ttk.Separator(root, orient="horizontal").pack(fill="x", padx=12)

    # --- AREA UTAMA (2 KOLOM SEDERHANA) ---
    kontainer = ttk.Frame(root, padding=12)
    kontainer.pack(fill="both", expand=True)
    kontainer.columnconfigure(0, weight=1)
    kontainer.columnconfigure(1, weight=1)
    kontainer.rowconfigure(0, weight=1)

    kolom_kiri = ttk.Frame(kontainer)
    kolom_kiri.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

    kolom_kanan = ttk.Frame(kontainer)
    kolom_kanan.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

    # ==================== KOLOM KIRI ====================
    grp_citra = ttk.LabelFrame(kolom_kiri, text="Input & Segmentasi Citra", padding=10)
    grp_citra.pack(fill="x", pady=(0, 8))

    bar_tombol = ttk.Frame(grp_citra)
    bar_tombol.pack(fill="x", pady=(0, 6))

    btn_upload = ttk.Button(bar_tombol, text="Pilih Foto Daun...")
    btn_upload.pack(side="left", padx=(0, 6))

    btn_paste = ttk.Button(bar_tombol, text="Tempel (Ctrl+V)")
    btn_paste.pack(side="left", padx=(0, 6))

    btn_cam = ttk.Button(bar_tombol, text="Buka Kamera Live")
    btn_cam.pack(side="left")

    lbl_nama_file = ttk.Label(grp_citra, text="File: belum ada gambar (Pilih file atau Ctrl+V)", foreground="#555555")
    lbl_nama_file.pack(anchor="w", pady=(0, 8))

    frame_gambar = ttk.Frame(grp_citra)
    frame_gambar.pack(fill="x")

    box_kiri = ttk.Frame(frame_gambar, width=225, height=205, relief="groove", borderwidth=1)
    box_kiri.pack(side="left", expand=True, padx=(0, 4))
    box_kiri.pack_propagate(False)
    ttk.Label(box_kiri, text="Citra & Kontur", font=("Segoe UI", 8)).pack(pady=2)
    lbl_img_asli = ttk.Label(box_kiri, text="(Kosong)", anchor="center")
    lbl_img_asli.pack(fill="both", expand=True)

    box_kanan = ttk.Frame(frame_gambar, width=225, height=205, relief="groove", borderwidth=1)
    box_kanan.pack(side="right", expand=True, padx=(4, 0))
    box_kanan.pack_propagate(False)
    ttk.Label(box_kanan, text="Masking HSV", font=("Segoe UI", 8)).pack(pady=2)
    lbl_img_mask = ttk.Label(box_kanan, text="(Kosong)", anchor="center")
    lbl_img_mask.pack(fill="both", expand=True)

    grp_fitur = ttk.LabelFrame(kolom_kiri, text="Ringkasan 14 Fitur Ekstraksi & Jarak Kelas", padding=10)
    grp_fitur.pack(fill="x", pady=(0, 8))

    lbl_detail_fitur = ttk.Label(
        grp_fitur,
        text=(
            "Warna HSV   : -\n"
            "Bentuk      : -\n"
            "Tekstur GLCM: -\n"
            "Jarak Fitur : -"
        ),
        font=("Consolas", 9),
        justify="left",
    )
    lbl_detail_fitur.pack(anchor="w")

    grp_dataset = ttk.LabelFrame(kolom_kiri, text="Dataset & Pelatihan", padding=10)
    grp_dataset.pack(fill="both", expand=True)

    lbl_stat_dataset = ttk.Label(grp_dataset, text="", justify="left")
    lbl_stat_dataset.pack(anchor="w", pady=(0, 8))

    btn_retrain = ttk.Button(grp_dataset, text="Latih Ulang Model (latih.py)")
    btn_retrain.pack(anchor="w")

    def perbarui_statistik_dataset():
        if not DATASET_DIR.exists():
            lbl_stat_dataset.config(text="Folder 'dataset/' tidak ditemukan.")
            return
        info = []
        total = 0
        for d in sorted(DATASET_DIR.iterdir()):
            if d.is_dir():
                jml = sum(len(list(d.glob(ext))) for ext in ("*.jpg", "*.jpeg", "*.png"))
                total += jml
                info.append(f"{d.name}: {jml}")
        baris_1 = " | ".join(info[:3])
        baris_2 = " | ".join(info[3:])
        lbl_stat_dataset.config(text=f"Total dataset: {total} file\n{baris_1}\n{baris_2}")

    perbarui_statistik_dataset()

    # ==================== KOLOM KANAN ====================
    grp_hasil = ttk.LabelFrame(kolom_kanan, text="Hasil Klasifikasi", padding=10)
    grp_hasil.pack(fill="x", pady=(0, 8))

    lbl_pred_utama = ttk.Label(grp_hasil, text="-", font=("Segoe UI", 12, "bold"))
    lbl_pred_utama.pack(anchor="w")

    lbl_pred_sub = ttk.Label(
        grp_hasil,
        text="Keyakinan: - | Latensi: - | Cahaya: -",
        foreground="#444444",
    )
    lbl_pred_sub.pack(anchor="w", pady=(2, 8))

    ttk.Separator(grp_hasil, orient="horizontal").pack(fill="x", pady=(0, 8))

    bar_widgets = []
    for k in KELAS_LIST:
        row = ttk.Frame(grp_hasil)
        row.pack(fill="x", pady=2)
        lbl_k = ttk.Label(row, text=k.capitalize(), width=14)
        lbl_k.pack(side="left")
        pb = ttk.Progressbar(row, orient="horizontal", mode="determinate", maximum=100)
        pb.pack(side="left", fill="x", expand=True, padx=6)
        lbl_pct = ttk.Label(row, text="0.0%", width=6, anchor="e")
        lbl_pct.pack(side="right")
        bar_widgets.append((lbl_k, pb, lbl_pct))

    grp_koreksi = ttk.LabelFrame(kolom_kanan, text="Koreksi & Tambah ke Dataset", padding=10)
    grp_koreksi.pack(fill="x", pady=(0, 8))

    ttk.Label(
        grp_koreksi,
        text="Simpan gambar uji ke folder kelas yang benar (atau 'tak_diketahui'):",
    ).pack(anchor="w", pady=(0, 6))

    row_simpan = ttk.Frame(grp_koreksi)
    row_simpan.pack(fill="x")

    opsi_koreksi = list(KELAS_LIST) + (["tak_diketahui"] if "tak_diketahui" not in KELAS_LIST else [])
    var_kelas_benar = tk.StringVar(value=opsi_koreksi[0] if opsi_koreksi else "")
    combo_kelas = ttk.Combobox(
        row_simpan, textvariable=var_kelas_benar, values=opsi_koreksi, state="readonly", width=18
    )
    combo_kelas.pack(side="left", padx=(0, 8))

    btn_simpan_ds = ttk.Button(row_simpan, text="Simpan ke Dataset", state="disabled")
    btn_simpan_ds.pack(side="left")

    grp_log = ttk.LabelFrame(kolom_kanan, text="Riwayat Uji Terakhir", padding=10)
    grp_log.pack(fill="both", expand=True)

    cols = ("Waktu", "Sumber", "Prediksi", "Yakin", "Cahaya")
    tree = ttk.Treeview(grp_log, columns=cols, show="headings", height=6)
    tree.heading("Waktu", text="Waktu")
    tree.heading("Sumber", text="Sumber")
    tree.heading("Prediksi", text="Prediksi")
    tree.heading("Yakin", text="Yakin")
    tree.heading("Cahaya", text="Cahaya")

    tree.column("Waktu", width=65, anchor="center")
    tree.column("Sumber", width=105, anchor="w")
    tree.column("Prediksi", width=155, anchor="w")
    tree.column("Yakin", width=55, anchor="center")
    tree.column("Cahaya", width=65, anchor="center")
    tree.pack(fill="both", expand=True)

    def muat_riwayat_log():
        for item in tree.get_children():
            tree.delete(item)
        if not LOG_FILE.exists():
            return
        with open(LOG_FILE, mode="r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if len(rows) <= 1:
            return
        for r in reversed(rows[-8:]):
            if r[0] == "Waktu":
                continue
            jam = r[0].split(" ")[-1] if " " in r[0] else r[0]
            sumber = r[1][:15] + ".." if len(r[1]) > 17 else r[1]
            status_singkat = "DRIFT" if "DRIFT" in r[7] else "NORMAL"
            tree.insert("", "end", values=(jam, sumber, r[2], f"{r[3]}%", status_singkat))

    muat_riwayat_log()

    # ==================== LOGIKA UTAMA ====================
    def prediksi_dari_frame(img_bgr, sumber_nama="Upload", simpan_log=True):
        t0 = time.perf_counter()
        fitur_1d = ekstrak_14_fitur(img_bgr)
        fitur = fitur_1d.reshape(1, -1)

        prob = MODEL.predict_proba(fitur)[0]
        idx = int(np.argmax(prob))
        skor_max = float(prob[idx])
        kelas_teratas = KELAS_LIST[idx]
        latensi_ms = (time.perf_counter() - t0) * 1000

        nilai_v = float(fitur_1d[2])
        z_score = (nilai_v - META_V["mean_v"]) / META_V["std_v"]
        drift_terdeteksi = abs(z_score) > AMBANG_Z_DRIFT
        status_drift = f"PERINGATAN DRIFT (|z|>{AMBANG_Z_DRIFT})" if drift_terdeteksi else "NORMAL"

        di_luar_distribusi, jarak_min, ambang_jarak = cek_di_luar_kelas(fitur_1d)

        # Logika gabungan kelas TAK DIKETAHUI (Out-of-Distribution / Keyakinan Rendah)
        if kelas_teratas == "tak_diketahui":
            label_pred = "TAK DIKETAHUI (Bukan 6 Kelas Utama)"
            dikenal = False
        elif di_luar_distribusi:
            label_pred = f"TAK DIKETAHUI (Fitur Asing, d={jarak_min:.1f})"
            dikenal = False
        elif skor_max < AMBANG_YAKIN:
            label_pred = f"TAK DIKETAHUI (Ragu: {kelas_teratas})"
            dikenal = False
        else:
            label_pred = f"DAUN {kelas_teratas.upper()}"
            dikenal = True

        if simpan_log:
            catat_log(sumber_nama, label_pred, skor_max * 100, latensi_ms, nilai_v, z_score, status_drift)

        return (
            label_pred, skor_max * 100, latensi_ms, dikenal,
            nilai_v, z_score, drift_terdeteksi, prob, fitur_1d, idx,
            jarak_min, ambang_jarak
        )

    def tampilkan_hasil_gambar(img, nama_file, path_aktif):
        state["path_file_aktif"] = path_aktif
        lbl_nama_file.config(text=f"File: {nama_file}", foreground="#111111")

        (
            label_pred, persen, ms, dikenal, val_v, z_sc,
            is_drift, prob, fitur_1d, idx_top, jarak_min, ambang_jarak
        ) = prediksi_dari_frame(img, sumber_nama=nama_file, simpan_log=True)

        mask, kotak = cari_mask_dan_kotak(img)
        img_kontur = img.copy()
        if kotak is not None:
            kx, ky, kw, kh = kotak
            warna_kotak = (0, 200, 0) if dikenal else (0, 120, 255)
            cv2.rectangle(img_kontur, (kx, ky), (kx + kw, ky + kh), warna_kotak, 3)

        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        state["photo_asli"] = bgr_ke_photoimage(img_kontur)
        state["photo_mask"] = bgr_ke_photoimage(mask_bgr)

        if state["photo_asli"]:
            lbl_img_asli.config(image=state["photo_asli"], text="")
        if state["photo_mask"]:
            lbl_img_mask.config(image=state["photo_mask"], text="")

        status_jarak = "ASING" if jarak_min > ambang_jarak else "Cocok"
        lbl_detail_fitur.config(
            text=(
                f"Warna HSV   : H={fitur_1d[0]:.1f}, S={fitur_1d[1]:.1f}, V={fitur_1d[2]:.1f}\n"
                f"Bentuk      : Circ={fitur_1d[6]:.3f}, Aspect={fitur_1d[7]:.2f}, Solid={fitur_1d[8]:.3f}\n"
                f"Tekstur GLCM: Contrast={fitur_1d[10]:.1f}, Homog={fitur_1d[12]:.3f}, Energy={fitur_1d[11]:.3f}\n"
                f"Jarak Kelas : {jarak_min:.2f} / batas {ambang_jarak:.2f} ({status_jarak})"
            )
        )

        warna_hasil = "#B00020" if (not dikenal or is_drift) else "#0B6623"
        status_cahaya = f"DRIFT (z={z_sc:.2f})" if is_drift else f"Normal (z={z_sc:.2f})"

        lbl_pred_utama.config(text=label_pred, foreground=warna_hasil)
        lbl_pred_sub.config(text=f"Keyakinan: {persen:.1f}% | Latensi: {ms:.2f} ms | Cahaya: {status_cahaya}")

        urutan = np.argsort(prob)[::-1]
        for rank, idx_k in enumerate(urutan):
            if rank >= len(bar_widgets):
                break
            lbl_k, pb, lbl_pct = bar_widgets[rank]
            nilai_p = float(prob[idx_k]) * 100
            lbl_k.config(
                text=KELAS_LIST[idx_k].capitalize(),
                font=("Segoe UI", 9, "bold" if rank == 0 else "normal"),
            )
            pb.config(value=nilai_p)
            lbl_pct.config(text=f"{nilai_p:.1f}%")

        var_kelas_benar.set("tak_diketahui" if not dikenal else KELAS_LIST[idx_top])
        btn_simpan_ds.config(state="normal")
        muat_riwayat_log()

    def pilih_file():
        path = filedialog.askopenfilename(
            title="Pilih Gambar Daun",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")],
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Gagal membaca file gambar.")
            return

        p = Path(path)
        tampilkan_hasil_gambar(img, p.name, p)

    def tempel_clipboard(event=None):
        try:
            clip = ImageGrab.grabclipboard()
        except Exception as err:
            messagebox.showerror("Error", f"Gagal membaca clipboard:\n{err}")
            return

        img_bgr = None
        nama_sumber = "Clipboard_Paste.png"

        if isinstance(clip, Image.Image):
            if clip.mode in ("RGBA", "LA") or (clip.mode == "P" and "transparency" in clip.info):
                rgba = clip.convert("RGBA")
                latar = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(latar, rgba).convert("RGB")
            else:
                rgb = clip.convert("RGB")
            img_bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
        elif isinstance(clip, list):
            for item in clip:
                p = Path(item)
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                    img_bgr = cv2.imread(str(p))
                    if img_bgr is not None:
                        nama_sumber = p.name
                        break

        if img_bgr is None:
            messagebox.showwarning(
                "Clipboard Kosong",
                "Tidak ada gambar di clipboard.\nKlik kanan gambar di internet -> 'Copy image', lalu tekan Ctrl+V."
            )
            return

        cv2.imwrite(str(CLIPBOARD_TEMP), img_bgr)
        tampilkan_hasil_gambar(img_bgr, nama_sumber, CLIPBOARD_TEMP)

    def simpan_ke_dataset():
        src_path = state["path_file_aktif"]
        if src_path is None or not src_path.exists():
            return

        kelas_tujuan = var_kelas_benar.get().strip()
        if not kelas_tujuan:
            return

        folder_tujuan = DATASET_DIR / kelas_tujuan
        folder_tujuan.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nama_baru = f"uji_{timestamp}_{src_path.name}"
        shutil.copy2(src_path, folder_tujuan / nama_baru)

        perbarui_statistik_dataset()
        btn_simpan_ds.config(state="disabled")
        messagebox.showinfo(
            "Tersimpan",
            f"Gambar disimpan ke dataset/{kelas_tujuan}/{nama_baru}\n"
            "Klik 'Latih Ulang Model (latih.py)' setelah selesai menambah data.",
        )

    def proses_retrain_thread():
        global MODEL, KELAS_LIST, X_DATA, Y_DATA, META_V, PROFIL_OOD
        if state["sedang_training"]:
            return
        state["sedang_training"] = True
        btn_retrain.config(state="disabled", text="Sedang melatih...")

        def worker():
            global MODEL, KELAS_LIST, X_DATA, Y_DATA, META_V, PROFIL_OOD
            try:
                jalankan_pelatihan()
                MODEL, KELAS_LIST, X_DATA, Y_DATA, META_V, PROFIL_OOD = muat_paket_model()
                root.after(0, lambda: selesai_retrain(True, None))
            except Exception as err:
                root.after(0, lambda: selesai_retrain(False, str(err)))

        def selesai_retrain(sukses, pesan_err):
            state["sedang_training"] = False
            btn_retrain.config(state="normal", text="Latih Ulang Model (latih.py)")
            if sukses:
                lbl_info_model.config(text=f"Kelas: {len(KELAS_LIST)} | Data Latih: {len(X_DATA)} citra")
                opsi_baru = list(KELAS_LIST) + (["tak_diketahui"] if "tak_diketahui" not in KELAS_LIST else [])
                combo_kelas.config(values=opsi_baru)
                perbarui_statistik_dataset()
                messagebox.showinfo("Selesai", f"Model selesai dilatih ulang ({len(X_DATA)} citra).")
            else:
                messagebox.showerror("Error", f"Gagal melatih model:\n{pesan_err}")

        threading.Thread(target=worker, daemon=True).start()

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

                    sekarang = time.time()
                    perlu_log = (sekarang - waktu_log_terakhir) >= 3.0
                    if perlu_log:
                        waktu_log_terakhir = sekarang

                    label_pred, persen, ms, dikenal, val_v, z_sc, is_drift, _, _, _, _, _ = prediksi_dari_frame(
                        area_roi, sumber_nama="Webcam_Live", simpan_log=perlu_log
                    )

                    label_teks = f"{label_pred} ({persen:.1f}%)"
                    if is_drift:
                        label_teks += f" [DRIFT z={z_sc:.1f}]"

                    warna_box = (0, 0, 255) if is_drift else ((0, 220, 0) if dikenal else (0, 140, 255))
                    warna_bg = (0, 0, 180) if is_drift else ((0, 170, 0) if dikenal else (0, 100, 220))

                    cv2.rectangle(tampilan, (x, y), (x + w, y + h), warna_box, 3)
                    (tw, th), _ = cv2.getTextSize(label_teks, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    y_teks_atas = min(h_f - th - 35, y + h + 5)
                    cv2.rectangle(tampilan, (x, y_teks_atas), (x + tw + 12, y_teks_atas + th + 10), warna_bg, -1)
                    cv2.putText(
                        tampilan, label_teks, (x + 6, y_teks_atas + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
                    )

            cv2.rectangle(tampilan, (0, h_f - 28), (w_f, h_f), (30, 30, 30), -1)
            cv2.putText(
                tampilan, f"Kalibrasi: {info_tombol} | ESC=Tutup", (10, h_f - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
            )

            cv2.imshow("Deteksi Daun Real-Time", tampilan)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif ord("1") <= key <= ord("9"):
                idx_kelas = key - ord("1")
                if idx_kelas < len(KELAS_LIST):
                    X_DATA.append(ekstrak_14_fitur(area_roi))
                    Y_DATA.append(idx_kelas)
                    MODEL.fit(np.array(X_DATA), np.array(Y_DATA))
                    joblib.dump({
                        "model": MODEL,
                        "kelas": KELAS_LIST,
                        "X": np.array(X_DATA),
                        "y": np.array(Y_DATA),
                        "metadata_v": META_V,
                        "profil_ood": PROFIL_OOD,
                    }, MODEL_PATH)
                    lbl_info_model.config(text=f"Kelas: {len(KELAS_LIST)} | Data Latih: {len(X_DATA)} citra")
                    print(f"[KALIBRASI] 1 sampel webcam '{KELAS_LIST[idx_kelas]}' ditambahkan & SVM diperbarui!")

        cap.release()
        cv2.destroyAllWindows()
        muat_riwayat_log()

    btn_upload.config(command=pilih_file)
    btn_paste.config(command=tempel_clipboard)
    btn_cam.config(command=buka_kamera_realtime)
    btn_simpan_ds.config(command=simpan_ke_dataset)
    btn_retrain.config(command=proses_retrain_thread)

    root.bind("<Control-v>", tempel_clipboard)
    root.bind("<Control-V>", tempel_clipboard)

    root.mainloop()


if __name__ == "__main__":
    jalankan_aplikasi()