# Panduan Deploy ke Hugging Face Spaces

Hasil akhir: aplikasi online di `https://huggingface.co/spaces/<username>/<nama-space>`, gratis.

## 0. Persiapan (sekali saja)

1. Salin keempat berkas `.keras` dari folder `models/` project lama ke folder `models/` project ini.
2. Cek versi TensorFlow yang dipakai saat model disimpan:
   ```
   pip show tensorflow
   ```
   Samakan angka versinya di `requirements.txt` (baris `tensorflow-cpu==...`).
3. Uji dulu di komputer sendiri: `streamlit run app.py`. Pastikan hasilnya sama dengan aplikasi lama.

## 1. Buat Space

1. Daftar atau masuk di https://huggingface.co
2. Klik foto profil → **New Space**.
3. Isi nama Space, misalnya `deteksi-ai-mobilenetv2`.
4. Pada **Space SDK** pilih **Docker** → template **Blank**.
5. Hardware: **CPU basic (free)**. Visibility: Public atau Private.
6. Klik **Create Space**.

## 2. Upload berkas

### Cara A: lewat browser (paling mudah)

1. Di halaman Space, buka tab **Files** → **Add file** → **Upload files**.
2. Seret semua isi folder project **kecuali** `.venv/`:
   `app.py`, `core/`, `ui/`, `models/`, `requirements.txt`, `Dockerfile`, `README.md`,
   `.gitattributes`, `.gitignore`, `.dockerignore`.
3. Klik **Commit changes to main**. Berkas `.keras` otomatis disimpan lewat Git LFS.

> Catatan: README.md di project ini menggantikan README bawaan Space. Bagian atasnya
> (`sdk: docker`, `app_port: 7860`) wajib ada, jadi jangan dihapus.

### Cara B: lewat git

```bash
git lfs install
git clone https://huggingface.co/spaces/<username>/<nama-space>
# salin isi folder project ke folder hasil clone (tanpa .venv), lalu:
cd <nama-space>
git add .
git commit -m "Deploy aplikasi deteksi citra"
git push
```
Saat diminta password, gunakan **Access Token** dari https://huggingface.co/settings/tokens
(buat token dengan izin *Write*), bukan password akun.

## 3. Tunggu build

Tab **App** akan menampilkan status *Building* (sekitar 3–10 menit karena menginstal
TensorFlow), lalu *Running*. Setelah itu aplikasi siap dipakai dan link-nya bisa dibagikan.

## Masalah yang sering muncul

| Gejala | Penyebab dan solusi |
|---|---|
| "Model berikut gagal dimuat" | Versi TensorFlow di `requirements.txt` berbeda dengan saat model disimpan. Samakan versinya. Pastikan juga keempat `.keras` benar-benar ter-upload (ukurannya bukan beberapa byte). |
| Unggah citra gagal (error 403) | Pastikan `Dockerfile` masih berisi `--server.enableXsrfProtection=false`. |
| Build gagal saat `pip install` | Buka tab **Logs** di Space untuk melihat pesan galatnya. |
| Aplikasi "Sleeping" | Space gratis tidur jika lama tidak dibuka. Buka link-nya, lalu tunggu sebentar sampai bangun. |
| Inferensi lebih lambat dari di laptop | Normal, karena server gratis hanya memakai CPU. |
