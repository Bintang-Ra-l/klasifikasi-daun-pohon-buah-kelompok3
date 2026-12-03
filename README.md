# Sistem Klasifikasi 6 Jenis Pohon Buah Berbasis Citra Daun
**Proyek Akhir Pengenalan Pola — Kelompok 3 (S1 Sistem Komputer, Universitas Sriwijaya)**

## Anggota Kelompok
- Bintang Ramadan (09011282429084)
- Fathan Magna Ahimsa (09011282429100)
- Muhammad Rifqu Akbar (09011282429109)
- Bumi Madilka Al-Fath (09011282429115)
- Aghnin Ni’am (09011282429117)

## Deskripsi Sistem
Aplikasi desktop berbasis Python (Tkinter) untuk mengklasifikasikan enam jenis pohon buah (**Nangka, Kelengkeng, Sawo, Kelapa, Jeruk, dan Jambu**) menggunakan ekstraksi 14 fitur warna (HSV), bentuk (morfologi), dan tekstur (GLCM) dengan model **Support Vector Machine (SVM) kernel RBF**.

## Struktur Berkas
- `praproses.py`: Modul segmentasi citra daun dan ekstraksi 14 fitur warna, bentuk, dan tekstur.
- `latih.py`: Skrip pelatihan, validasi, dan penyimpanan pipeline model ke `model/model_daun.joblib`.
- `aplikasi_gui.py`: Antarmuka desktop Windows untuk prediksi unggahan foto daun dan deteksi webcam.
- `dataset/`: Folder dataset citra daun per kelas.
- `model/`: Folder penyimpanan model terlatih dan metadata.

## Cara Menjalankan
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt

## 1. latih model :
python latih.py

## 2. jalankan aplikasi deskop

---

### 3. Unggah Proyek ke GitHub (Lewat Terminal / VS Code)
Buka terminal di VS Code pada folder proyekmu, lalu jalankan perintah berikut secara berurutan :

```bash
git init
git add .
git commit -m "Inisialisasi proyek klasifikasi daun pohon buah Kelompok 3"
git branch -M main
git remote add origin https://github.com/Bintang-Ra-l/klasifikasi-daun-pohon-buah-kelompok3
git push -u origin main

## Pernyataan Integritas Akademik
Dataset sekunder berasal dari MedicinalPlantAnnotation v18 (Public Domain) dan Coconut Leaf Disease v1 (CC BY 4.0). Penyusunan dokumentasi dan kerangka awal kode menggunakan bantuan Google Gemini sebagai alat bantu penyuntingan, sedangkan seluruh rancangan teknis, kurasi data, dan verifikasi sistem dilakukan oleh Kelompok 3.