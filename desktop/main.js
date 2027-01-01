// Sentinel CCTV AI — Electron Main Process
// Menjalankan server.js sebagai backend in-process lalu menampilkannya
// di jendela aplikasi (bukan browser).
const { app, BrowserWindow, dialog } = require('electron');
const path = require('path');
const fs = require('fs');
const http = require('http');
const net = require('net');

const PORT = 3000;
const SERVER_URL = `http://localhost:${PORT}`;
let mainWindow = null;

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
    app.quit();
} else {
    app.on('second-instance', () => {
        if (mainWindow) {
            if (mainWindow.isMinimized()) mainWindow.restore();
            mainWindow.focus();
        }
    });

    function createWindow() {
        mainWindow = new BrowserWindow({
            width: 1360,
            height: 860,
            minWidth: 1024,
            minHeight: 680,
            title: 'Sentinel CCTV AI',
            icon: path.join(__dirname, 'icon.png'),
            autoHideMenuBar: true,
            backgroundColor: '#0b1220',
            webPreferences: {
                contextIsolation: true,
                nodeIntegration: false
            }
        });
        mainWindow.loadURL(SERVER_URL);
        mainWindow.on('closed', () => { mainWindow = null; });
    }

    function portOpen() {
        return new Promise((resolve) => {
            const sock = new net.Socket();
            sock.setTimeout(800);
            sock.once('connect', () => { sock.destroy(); resolve(true); });
            sock.once('timeout', () => { sock.destroy(); resolve(false); });
            sock.once('error', () => { sock.destroy(); resolve(false); });
            sock.connect(PORT, '127.0.0.1');
        });
    }

    async function waitForServer(tries = 120) {
        for (let i = 0; i < tries; i++) {
            const ok = await new Promise((resolve) => {
                const req = http.get(SERVER_URL + '/api/system/info', (res) => {
                    res.resume();
                    resolve(res.statusCode === 200);
                });
                req.setTimeout(1000, () => { req.destroy(); resolve(false); });
                req.on('error', () => resolve(false));
            });
            if (ok) return true;
            await new Promise(r => setTimeout(r, 500));
        }
        return false;
    }

    app.whenReady().then(async () => {
        // Direktori data writable: %APPDATA%/sentinel-cctv-ai
        // (file app ada di dalam app.asar yang read-only)
        const userData = app.getPath('userData');
        fs.mkdirSync(userData, { recursive: true });
        process.env.PORTABLE_EXECUTABLE_DIR = userData;

        // Salin yt-dlp.exe ke userData bila belum ada (dev & packaged)
        try {
            const dest = path.join(userData, 'yt-dlp.exe');
            if (!fs.existsSync(dest)) {
                const src = app.isPackaged
                    ? path.join(process.resourcesPath, 'yt-dlp.exe')
                    : path.join(__dirname, '..', 'yt-dlp.exe');
                if (fs.existsSync(src)) fs.copyFileSync(src, dest);
            }
        } catch (e) { console.error('Gagal menyalin yt-dlp:', e.message); }

        // Bila server sudah berjalan (mis. npm start), langsung pakai
        if (await portOpen()) {
            createWindow();
            return;
        }

        // Jalankan server in-process — PORTABLE_EXECUTABLE_DIR membuat
        // BASE_DIR = userData sehingga semua data writable.
        try {
            require('../server.js');
        } catch (e) {
            dialog.showErrorBox('Sentinel CCTV AI', 'Gagal menjalankan server internal:\n' + e.message);
            app.quit();
            return;
        }

        const ready = await waitForServer();
        if (!ready) {
            dialog.showErrorBox('Sentinel CCTV AI', 'Server internal tidak merespons. Periksa log konsol.');
            app.quit();
            return;
        }
        createWindow();
    });

    app.on('window-all-closed', () => {
        app.quit();
    });
}
