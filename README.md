# AI Driver Monitoring System
Model asli YOLOv8s best.pt dari ZIP pengguna. Tidak ada training ulang.

## Windows lokal
Install Python 3.12 (64-bit) dengan launcher py. Ekstrak ZIP lalu klik start_windows.bat. Internet diperlukan untuk instalasi. Alternatif PowerShell dari folder project:

```
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe test_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka http://localhost:8501 di Chrome/Edge. Klik START, izinkan kamera. Ubah pengaturan saat stream berhenti. Tes model memakai gambar kosong hanya untuk smoke test, bukan evaluasi akurasi.

## Cloud / HP
Buat repository GitHub (pastikan izin membagikan model dan grafik). Upload isi folder project, termasuk models/best.pt. Masuk https://share.streamlit.io, buat app dari repository, pilih app.py dan Python 3.12 jika tersedia. Buka URL HTTPS hasil deploy di Chrome Android atau Safari iOS, izinkan kamera. Pilih kamera depan/belakang. Kamera HP melalui IP LAN HTTP biasa mungkin diblokir browser. STUN tersedia; jika koneksi cloud gagal, konfigurasi TURN pada Streamlit Secrets:

```toml
[turn]
urls = ["turn:HOST:3478"]
username = "USERNAME"
credential = "PASSWORD"
```
Gunakan kredensial TURN yang sah dan jangan commit secrets. Video dikirim ke server untuk inferensi; hindari data sensitif. Tidak ada penyimpanan frame di kode aplikasi.

## Perilaku
Enam label asli. Status memilih risiko dengan confidence tertinggi jika ada, jika tidak memilih focused, atau unknown jika tidak ada kelas perilaku. Objek HP/rokok saja tidak menentukan perilaku. Tidak ada smoothing temporal; status dapat berubah antar-frame. Confidence bukan probabilitas keselamatan. Demo dalam keadaan diam saja.

## Validasi
Kode diperiksa sintaks, label checkpoint diperiksa secara statis. Instalasi library, inferensi, webcam dan cloud belum teruji karena environment pembuatan tidak memiliki akses paket/kamera. Versi Ultralytics sesuai notebook; jika pip tidak dapat menemukannya atau checkpoint gagal dimuat, periksa pesan error dan gunakan environment yang kompatibel dengan training. Grafik bukan bukti performa live.

Cloud package: optional secrets fix included. Python 3.12 recommended. Core library versions pinned to successful Windows installation log; Linux compatibility not verified.
