---
title: Deteksi Citra Real vs AI-Generated
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Klasifikasi Citra Real vs AI-Generated (MobileNetV2)

Aplikasi Streamlit untuk mengevaluasi ketahanan (robustness) empat skenario pelatihan
MobileNetV2 (S1 Pristine, S2 Structured, S3 Random Mix, S4 Degraded-Only) terhadap
empat kondisi citra uji: Pristine, LR112, JPEG QF65, dan Gaussian blur σ = 3.

## Struktur folder

```
deteksi-ai/
├── app.py                 # Alur halaman: sidebar → model → unggah → pratinjau → hasil → CSV
├── core/                  # Logika inti, tidak bergantung pada Streamlit
│   ├── config.py          # Konstanta (224 px, threshold 0,5, ambigu 0,55) dan daftar skenario
│   ├── preprocessing.py   # Center crop 224 dan tiga degradasi, identik dengan kode pelatihan
│   ├── model_loader.py    # Mencari dan memuat berkas .keras (3 cara cadangan)
│   └── inference.py       # Prediksi, label (Real / AI / Ambigu), konsensus, tabel CSV
├── ui/                    # Tampilan saja
│   ├── styles.py          # CSS gaya iOS
│   └── components.py      # Header, pratinjau, kartu hasil, kartu komparasi
├── models/                # Empat berkas .keras (disimpan dengan Git LFS)
├── requirements.txt       # Library Python
├── Dockerfile             # Resep server untuk Hugging Face Spaces
├── .gitignore             # Berkas yang tidak ikut di-upload (.venv, node_modules, dll.)
└── .gitattributes         # Menandai .keras agar disimpan lewat Git LFS
```

Aturannya sederhana: `core/` menghitung, `ui/` menggambar, `app.py` menyambungkan keduanya.

## Alur kerja aplikasi

1. **Muat model** (`load_all_models`). Keempat model dimuat sekali dan disimpan di cache
   (`st.cache_resource`), jadi pengunjung berikutnya tidak menunggu lagi. Jika satu model
   gagal dimuat, aplikasi berhenti dengan pesan galat dan tidak memakai bobot acak.
2. **Unggah citra**. Berkas rusak ditangani dengan pesan galat.
3. **Prapemrosesan** (`prepare_image`). Center crop 224 × 224 tanpa resize (citra kecil
   diperbesar seperlunya), lalu diberi degradasi sesuai kondisi yang dipilih.
4. **Inferensi** hanya setelah tombol ditekan. Keempat model selalu dijalankan sekaligus,
   sehingga pindah antara "Model Tunggal" dan "Komparasi 4 Model" tidak perlu menghitung ulang.
   Waktu inferensi hanya mengukur `model.predict`.
5. **Label**: "Ambigu" jika max(p, 1 − p) < 0,55; selain itu "AI-Generated" jika p ≥ 0,5,
   dan "Real Image" jika p < 0,5.
6. **Konsensus**: label terbanyak dari empat model; jika seri (mis. 2 lawan 2) ditampilkan
   "Tidak ada mayoritas".

## Menjalankan di komputer sendiri

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Hugging Face Spaces

Lihat panduan langkah demi langkah di `DEPLOY.md`.
