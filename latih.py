from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from praproses import ekstrak_14_fitur

def jalankan_pelatihan():
    dataset_dir = Path("dataset")
    kelas_list = sorted([d.name for d in dataset_dir.iterdir() if d.is_dir()])
    if len(kelas_list) < 2:
        raise RuntimeError("Minimal butuh 2 folder kelas di dalam folder 'dataset/'!")

    X, y = [], []
    for idx, nama_kelas in enumerate(kelas_list):
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for img_path in (dataset_dir / nama_kelas).glob(ext):
                img = cv2.imread(str(img_path))
                if img is not None:
                    X.append(ekstrak_14_fitur(img))
                    y.append(idx)

    X = np.array(X)
    y = np.array(y)
    print(f"[INFO] Total foto dimuat: {len(X)} citra | Kelas: {kelas_list}")

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Menggunakan k-NN (k=3, pembobotan jarak) + StandardScaler (sesuai Praktik 2)
    k_val = min(3, len(X_latih) // len(kelas_list))
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=max(1, k_val), weights="distance", metric="manhattan")
    )

    n_splits = min(3, int(np.bincount(y_latih).min()))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        skor_cv = cross_val_score(model, X_latih, y_latih, cv=cv)
        print(f"[EVALUASI] Akurasi {n_splits}-Fold CV: {skor_cv.mean()*100:.1f}%")

    model.fit(X_latih, y_latih)
    akurasi_uji = model.score(X_uji, y_uji)
    print(f"[EVALUASI] Akurasi Data Uji: {akurasi_uji*100:.1f}%")

    Path("model").mkdir(exist_ok=True)
    # Simpan juga X_latih dan y_latih agar bisa tambah sampel langsung dari webcam jika perlu
    joblib.dump({"model": model, "kelas": kelas_list, "X": X, "y": y}, "model/model_daun.joblib")
    print("[SELESAI] Model k-NN tersimpan ke 'model/model_daun.joblib'")

if __name__ == "__main__":
    jalankan_pelatihan()