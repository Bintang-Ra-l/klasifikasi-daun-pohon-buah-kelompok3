from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from praproses import ekstrak_14_fitur

def jalankan_pelatihan():
    dataset_dir = Path("dataset")
    kelas_list = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    if len(kelas_list) < 2:
        raise RuntimeError("Minimal butuh 2 folder kelas di dalam folder 'dataset/'!")

    X, y = [], []
    for idx, nama_kelas in enumerate(kelas_list):
        jumlah_kelas = 0
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in (dataset_dir / nama_kelas).glob(ext):
                img = cv2.imread(str(img_path))
                if img is not None:
                    X.append(ekstrak_14_fitur(img))
                    y.append(idx)
                    jumlah_kelas += 1
        print(f"  - Kelas '{nama_kelas}': {jumlah_kelas} citra")

    X = np.array(X)
    y = np.array(y)
    print(f"[INFO] Total foto dimuat: {len(X)} citra\n")

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Hitung statistik kecerahan kanal V (indeks ke-2 pada fitur) dari data latih
    v_latih = X_latih[:, 2]
    mean_v = float(np.mean(v_latih))
    std_v = float(np.std(v_latih)) + 1e-6

    # Pipeline StandardScaler + SVM RBF (tanpa probability=True agar bebas warning)
    pipe_svm = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced", random_state=42)
    )

    kelas_aktif = np.unique(y_latih)
    n_splits = min(5, int(np.bincount(y_latih)[kelas_aktif].min()))

    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        param_grid = {
            "svc__C": [1, 10, 50],
            "svc__gamma": ["scale", 0.01, 0.1]
        }
        grid = GridSearchCV(pipe_svm, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        grid.fit(X_latih, y_latih)
        best_svm = grid.best_estimator_
        print(f"[EVALUASI] Best Params: {grid.best_params_}")
        print(f"[EVALUASI] {n_splits}-Fold Macro F1-Score: {grid.best_score_*100:.2f}%")
    else:
        best_svm = pipe_svm
        best_svm.fit(X_latih, y_latih)

    # Bungkus dengan CalibratedClassifierCV agar tetap mendukung predict_proba() di GUI
    model = CalibratedClassifierCV(best_svm, cv="prefit") if n_splits < 2 else CalibratedClassifierCV(best_svm, cv=3, ensemble=False)
    model.fit(X_latih, y_latih)

    y_pred = model.predict(X_uji)
    macro_f1_uji = f1_score(y_uji, y_pred, average="macro")
    akurasi_uji = model.score(X_uji, y_uji)
    print(f"[EVALUASI] Data Uji -> Akurasi: {akurasi_uji*100:.2f}% | Macro F1-Score: {macro_f1_uji*100:.2f}%")
    print("\nLaporan Klasifikasi Data Uji:")
    print(classification_report(
        y_uji, y_pred,
        labels=list(range(len(kelas_list))),
        target_names=kelas_list,
        zero_division=0
    ))

    Path("model").mkdir(exist_ok=True)
    paket_simpan = {
        "model": model,
        "kelas": kelas_list,
        "X": X,
        "y": y,
        "metadata_v": {"mean_v": mean_v, "std_v": std_v}
    }
    joblib.dump(paket_simpan, "model/model_daun.joblib")
    print(f"[SELESAI] Model SVM RBF & metadata (Mean V={mean_v:.2f}, Std V={std_v:.2f}) tersimpan!")

if __name__ == "__main__":
    jalankan_pelatihan()