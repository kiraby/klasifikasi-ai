# Klasifikasi Citra Real vs AI-Generated (MobileNetV2)

Aplikasi Streamlit untuk mengevaluasi ketahanan (robustness) empat skenario pelatihan
MobileNetV2 (S1 Pristine, S2 Structured, S3 Random Mix, S4 Degraded-Only) terhadap
empat kondisi citra uji: Pristine, LR112, JPEG QF65, dan Gaussian blur σ = 3.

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
