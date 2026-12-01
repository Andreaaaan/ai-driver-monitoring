# AI Driver Monitoring — tanpa TURN
Menggunakan kamera browser dan Streamlit Custom Component v1. Frame JPEG dikirim satu per satu melalui koneksi Streamlit; hasil YOLO dikembalikan sebelum frame berikutnya. Tidak ada WebRTC, STUN, TURN, atau server API tambahan. Live preview dan hasil deteksi terpisah. FPS hasil bergantung pada CPU/jaringan.

## Lokal Windows
Jalankan `start_windows.bat` atau gunakan environment yang sudah terinstal: `python -m streamlit run app.py`. Kamera memerlukan localhost atau HTTPS.

## Update GitHub / Streamlit Cloud
Upload app.py, requirements.txt, README.md dan folder camera_component/ beserta seluruh isinya ke root repository lama. Model, detector.py, assets, packages.txt, config tetap sama. Commit ke branch deployment. Reboot app jika perlu. Secrets TURN tidak diperlukan. Python 3.12. Mulai dengan resolusi 320, target 3 FPS.

Uji START/STOP, akses kamera laptop dan HP, keempat perilaku saat diam, dan halaman performance. Jika kamera ditolak, periksa izin browser, HTTPS, dan akses kamera dari aplikasi lain. Jika server tidak merespons, lihat Manage app / logs. Jangan gunakan untuk keputusan keselamatan. Frame tidak ditulis ke disk oleh aplikasi, tetapi dikirim ke server dan hasil terakhir disimpan sementara dalam sesi.

Pemeriksaan sintaks dilakukan; inferensi dan pengujian browser/cloud belum dilakukan pada paket ini.

## Update model
YOLOv8s uses models/last.pt. Model comparison uses both training CSV files. Faster R-CNN checkpoint is not included in deployment: 165.83 MB exceeds GitHub normal file limit, and foreground class mapping is not provided. Original Faster R-CNN ZIP is retained by user. Validation curves are not a common held-out test.
