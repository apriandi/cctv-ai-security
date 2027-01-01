# AI CCTV Bulb V380, Video Search & Security Tracking Viewer

Aplikasi Node.js + WebGL AI untuk pemantauan video, webcam, dan CCTV Bulb V380 secara real-time dengan pengenalan wajah, deteksi penyusup zona rumah, kurir/ojol (SPX, JNE, J&T, Gojek, Grab), hewan/hama, pencarian stempel waktu (MM:SS) pada video, auto-screenshot kejadian, serta peringatan Email dan WhatsApp.

## Cara Instalasi & Menjalankan

1. Ekstrak file ZIP ini ke sebuah folder.
2. Buka terminal di dalam folder proyek, lalu jalankan:
   ```bash
   npm install
   ```
   Perintah ini otomatis mengunduh seluruh library AI (`face-api.js`, `TensorFlow.js`, `COCO-SSD`, `MobileNet`, `HLS.js`), binary `ffmpeg-static`, serta 8 file bobot model AI ke `public/models/`.
3. Jalankan server:
   ```bash
   npm start
   ```
4. Buka browser dan akses `http://localhost:3000`.

## Menghubungkan CCTV Bulb V380
- **Jalur RTSP:** Buat file `ceshi.ini` di MicroSD kamera berisi:
  ```ini
  [CONST_PARAM]
  rtsp=1
  ```
  Restart kamera, lalu masukkan URL `rtsp://user:pass@IP_KAMERA:554/live/ch00_1` di tab **CCTV V380 (RTSP/HLS)**.
- **Jalur Share V380 App:** Buka V380 di PC/Emulator/Mirroring HP, lalu pilih tab **Share Layar V380 App**.
