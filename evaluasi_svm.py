from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from praproses import ekstrak_14_fitur

DATASET_DIR = Path("dataset")
HASIL_DIR = Path("logs")
HASIL_DIR.mkdir(exist_ok=True)


def jalankan_evaluasi_svm():
    if not DATASET_DIR.exists():
        raise FileNotFoundError("Folder 'dataset/' tidak ditemukan!")

    kelas_list = sorted([d.name for d in DATASET_DIR.iterdir() if d.is_dir()])
    if len(kelas_list) < 2:
        raise RuntimeError("Minimal butuh 2 folder kelas yang terisi di 'dataset/'!")

    X, y = [], []
    for idx, nama_kelas in enumerate(kelas_list):
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in (DATASET_DIR / nama_kelas).glob(ext):
                img = cv2.imread(str(img_path))
                if img is not None:
                    X.append(ekstrak_14_fitur(img))
                    y.append(idx)

    X = np.array(X)
    y = np.array(y)

    # Pembagian 80% Latih dan 20% Uji terstratifikasi
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    kelas_aktif = np.unique(y_latih)
    n_splits = min(5, int(np.bincount(y_latih)[kelas_aktif].min()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    laporan = []
    def catat(teks=""):
        print(teks)
        laporan.append(teks)

    catat("=" * 68)
    catat("LAPORAN TUNING, STUDI ABLASI & EVALUASI MODEL SVM RBF")
    catat("=" * 68)
    catat(f"Total Citra: {len(X)} | Latih: {len(X_latih)} | Uji: {len(X_uji)} | CV: {n_splits}-Fold")

    # ---------------------------------------------------------
    # 1. PENYETELAN HIPERPARAMETER (GRID SEARCH) SVM RBF
    # ---------------------------------------------------------
    pipe = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", random_state=42)
    )
    param_grid = {
        "svc__C": [0.1, 1, 10, 50, 100],
        "svc__gamma": ["scale", "auto", 0.001, 0.01, 0.1]
    }

    t0 = time.perf_counter()
    grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
    grid.fit(X_latih, y_latih)
    durasi_tuning = time.perf_counter() - t0

    best_model = grid.best_estimator_
    catat("\n[1] HASIL HYPERPARAMETER TUNING (5-FOLD CV)")
    catat(f"  - Parameter Terbaik   : {grid.best_params_}")
    catat(f"  - Macro F1-Score CV   : {grid.best_score_ * 100:.2f}%")
    catat(f"  - Waktu Pencarian     : {durasi_tuning:.2f} detik")

    # ---------------------------------------------------------
    # 2. STUDI ABLASI: KONTRIBUSI KELOMPOK FITUR (TUNGGAL VS GABUNGAN)
    # ---------------------------------------------------------
    # Indeks fitur di praproses.py:
    # 0..5   -> Warna HSV (6 fitur)
    # 6..9   -> Morfologi Bentuk (4 fitur)
    # 10..13 -> Tekstur GLCM (4 fitur)
    skenario_fitur = {
        "Warna HSV Saja (6 fitur)"          : list(range(0, 6)),
        "Bentuk Saja (4 fitur)"             : list(range(6, 10)),
        "Tekstur GLCM Saja (4 fitur)"       : list(range(10, 14)),
        "Warna + Bentuk (10 fitur)"         : list(range(0, 10)),
        "Warna + Tekstur (10 fitur)"        : list(range(0, 6)) + list(range(10, 14)),
        "Bentuk + Tekstur (8 fitur)"        : list(range(6, 14)),
        "Gabungan Semua Fitur (14 fitur)"   : list(range(0, 14)),
    }

    catat("\n[2] STUDI ABLASI KONTRIBUSI FITUR (MENGGUNAKAN BEST PARAMS)")
    catat(f"  {'Kombinasi Fitur':<34} | {'Macro F1 CV':<12} | {'Macro F1 Uji':<12} | {'Akurasi Uji':<11}")
    catat("  " + "-" * 75)

    best_c = grid.best_params_["svc__C"]
    best_gamma = grid.best_params_["svc__gamma"]

    for nama_skenario, idx_fitur in skenario_fitur.items():
        X_lat_sub = X_latih[:, idx_fitur]
        X_uji_sub = X_uji[:, idx_fitur]

        skor_cv_sub = []
        for tr_idx, val_idx in cv.split(X_lat_sub, y_latih):
            clf_fold = make_pipeline(
                StandardScaler(),
                SVC(kernel="rbf", C=best_c, gamma=best_gamma, class_weight="balanced", random_state=42)
            )
            clf_fold.fit(X_lat_sub[tr_idx], y_latih[tr_idx])
            pred_val = clf_fold.predict(X_lat_sub[val_idx])
            skor_cv_sub.append(f1_score(y_latih[val_idx], pred_val, average="macro"))

        clf_full = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=best_c, gamma=best_gamma, class_weight="balanced", random_state=42)
        )
        clf_full.fit(X_lat_sub, y_latih)
        pred_sub = clf_full.predict(X_uji_sub)

        f1_cv_mean = np.mean(skor_cv_sub) * 100.0
        f1_uji_sub = f1_score(y_uji, pred_sub, average="macro") * 100.0
        acc_uji_sub = accuracy_score(y_uji, pred_sub) * 100.0

        catat(f"  {nama_skenario:<34} | {f1_cv_mean:>10.2f}% | {f1_uji_sub:>10.2f}% | {acc_uji_sub:>9.2f}%")

    # ---------------------------------------------------------
    # 3. EVALUASI DETAIL & CONFUSION MATRIX PADA DATA UJI (14 FITUR)
    # ---------------------------------------------------------
    y_pred_akhir = best_model.predict(X_uji)
    acc_akhir = accuracy_score(y_uji, y_pred_akhir) * 100.0
    f1_akhir = f1_score(y_uji, y_pred_akhir, average="macro") * 100.0

    catat("\n[3] PERFORMA AKHIR MODEL SVM RBF (14 FITUR) PADA DATA UJI")
    catat(f"  - Akurasi Uji        : {acc_akhir:.2f}%")
    catat(f"  - Macro F1-Score Uji : {f1_akhir:.2f}%\n")
    catat(classification_report(
        y_uji, y_pred_akhir,
        labels=list(range(len(kelas_list))),
        target_names=kelas_list,
        zero_division=0
    ))

    cm = confusion_matrix(y_uji, y_pred_akhir, labels=list(range(len(kelas_list))))
    df_cm = pd.DataFrame(cm, index=[f"Asli_{k}" for k in kelas_list], columns=[f"Pred_{k}" for k in kelas_list])

    catat("[4] CONFUSION MATRIX DATA UJI")
    catat(df_cm.to_string())
    catat("=" * 68)

    # Simpan laporan teks dan CSV confusion matrix
    out_txt = HASIL_DIR / "hasil_evaluasi_svm.txt"
    out_cm = HASIL_DIR / "confusion_matrix_svm.csv"
    out_txt.write_text("\n".join(laporan), encoding="utf-8")
    df_cm.to_csv(out_cm)

    print(f"\n[SELESAI] Laporan tersimpan di: {out_txt}")
    print(f"[SELESAI] Confusion matrix CSV tersimpan di: {out_cm}")


if __name__ == "__main__":
    jalankan_evaluasi_svm()