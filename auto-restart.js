// Helper restart otomatis — dipanggil DETACHED dari server.js setelah update
// berhasil (npm update, audit fix, model AI, yt-dlp). Server lama dimatikan
// lalu instance baru dijalankan tanpa jendela console.
const { spawn } = require('child_process');
const path = require('path');
const BASE = __dirname;
const delay = (ms) => new Promise(r => setTimeout(r, ms));

(async () => {
    try {
        await delay(1800); // beri waktu response HTTP terakhir terkirim ke client

        // Hentikan instance lama (stop-server.js membaca server.pid / port)
        await new Promise((resolve) => {
            const s = spawn(process.execPath, [path.join(BASE, 'stop-server.js')], {
                cwd: BASE, stdio: 'ignore', windowsHide: true
            });
            s.on('exit', resolve);
            s.on('error', resolve);
            setTimeout(resolve, 8000); // jangan sampai helper menggantung
        });

        await delay(1500); // tunggu port 3000 benar-benar bebas

        const child = spawn(process.execPath, [path.join(BASE, 'server.js')], {
            cwd: BASE,
            detached: true,
            stdio: 'ignore',
            windowsHide: true
        });
        child.unref();
    } catch (e) {
        // Gagal restart otomatis — user tetap bisa start manual via npm start
    }
})();
