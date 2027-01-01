const express = require('express');
const fs = require('fs');
const path = require('path');
const multer = require('multer');
const nodemailer = require('nodemailer');
const axios = require('axios');
const { spawn, execFile, exec } = require('child_process');
const os = require('os');
const net = require('net');

let isSea = false;
try {
    isSea = require('node:sea').isSea();
} catch (e) {}

const IS_COMPILED = Boolean(process.pkg) || isSea || Boolean(process.env.PORTABLE_EXECUTABLE_DIR);
const ASSET_DIR = __dirname;
const BASE_DIR = IS_COMPILED
    ? (process.env.PORTABLE_EXECUTABLE_DIR || path.dirname(process.execPath))
    : __dirname;

function resolveFfmpegBinary() {
    let rawPath = null;
    try {
        rawPath = require('ffmpeg-static');
    } catch (e) {}
    if (!rawPath) return 'ffmpeg';

    if (IS_COMPILED || rawPath.includes('snapshot')) {
        const ext = process.platform === 'win32' ? '.exe' : '';
        const targetFfmpeg = path.join(BASE_DIR, `ffmpeg${ext}`);
        try {
            if (!fs.existsSync(targetFfmpeg) && fs.existsSync(rawPath)) {
                fs.copyFileSync(rawPath, targetFfmpeg);
                if (process.platform !== 'win32') fs.chmodSync(targetFfmpeg, 0o755);
            }
            if (fs.existsSync(targetFfmpeg)) return targetFfmpeg;
        } catch (e) {}
    }
    return rawPath;
}

const ffmpegPath = resolveFfmpegBinary();

const app = express();
const PORT = parseInt(process.env.PORT, 10) || 3000;

const ASSET_PUBLIC_DIR = path.join(ASSET_DIR, 'public');
const PUBLIC_DIR = path.join(BASE_DIR, 'public');
const DATASETS_DIR = path.join(PUBLIC_DIR, 'datasets');
const EVENTS_DIR = path.join(PUBLIC_DIR, 'events');
const UPLOADS_DIR = path.join(PUBLIC_DIR, 'uploads');
const HLS_DIR = path.join(PUBLIC_DIR, 'hls');
const MODELS_DIR = path.join(PUBLIC_DIR, 'models');

const EVENTS_LOG_FILE = path.join(BASE_DIR, 'events_log.json');
const SAVED_SEARCH_FILE = path.join(BASE_DIR, 'saved_searches.json');
const ALERT_CONFIG_FILE = path.join(BASE_DIR, 'alert_config.json');
const VECTORS_CACHE_FILE = path.join(BASE_DIR, 'datasets_vectors.json');
const DATASET_GROUPS_FILE = path.join(BASE_DIR, 'dataset_groups.json');
const CAMERAS_FILE = path.join(BASE_DIR, 'cameras.json');
const YTDLP_EXE_PATH = path.join(BASE_DIR, 'yt-dlp.exe');

['people', 'couriers', 'animals', 'objects'].forEach(sub => {
    const dir = path.join(DATASETS_DIR, sub);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
});
[EVENTS_DIR, UPLOADS_DIR, HLS_DIR, MODELS_DIR].forEach(dir => {
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
});

async function ensureModelsDownloaded() {
    try {
        const customSetup = require('./setup-models');
        if (customSetup && typeof customSetup.ensureModelsDownloaded === 'function') {
            return await customSetup.ensureModelsDownloaded();
        }
    } catch (e) {}

    const assetModelsDir = path.join(ASSET_PUBLIC_DIR, 'models');
    if (ASSET_PUBLIC_DIR !== PUBLIC_DIR && fs.existsSync(assetModelsDir)) {
        return;
    }

    const baseUrl = 'https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights';
    const requiredFaceFiles = [
        'ssd_mobilenetv1_model-weights_manifest.json',
        'ssd_mobilenetv1_model-shard1',
        'ssd_mobilenetv1_model-shard2',
        'tiny_face_detector_model-weights_manifest.json',
        'tiny_face_detector_model-shard1',
        'face_landmark_68_model-weights_manifest.json',
        'face_landmark_68_model-shard1',
        'face_recognition_model-weights_manifest.json',
        'face_recognition_model-shard1',
        'face_recognition_model-shard2'
    ];

    for (const file of requiredFaceFiles) {
        const dest = path.join(MODELS_DIR, file);
        if (!fs.existsSync(dest)) {
            console.log(`Mengunduh model wajah: ${file}...`);
            const resp = await axios.get(`${baseUrl}/${file}`, { responseType: 'arraybuffer', timeout: 60000 });
            fs.writeFileSync(dest, Buffer.from(resp.data));
        }
    }
}

app.use(express.static(PUBLIC_DIR));
if (ASSET_PUBLIC_DIR !== PUBLIC_DIR && fs.existsSync(ASSET_PUBLIC_DIR)) {
    app.use(express.static(ASSET_PUBLIC_DIR));
}
app.use(express.json({ limit: '50mb' }));

function resolveLibPath(pkgSubPath, fallbackRelPath) {
    try {
        return require.resolve(pkgSubPath);
    } catch (e) {
        const inAsset = path.join(ASSET_DIR, 'node_modules', fallbackRelPath);
        if (fs.existsSync(inAsset)) return inAsset;
        return path.join(BASE_DIR, 'node_modules', fallbackRelPath);
    }
}

// Sajikan library AI frontend secara lokal dari node_modules (100% offline)
const LOCAL_LIBS = {
    '/libs/face-api.min.js': resolveLibPath('face-api.js/dist/face-api.min.js', 'face-api.js/dist/face-api.min.js'),
    '/libs/tf.min.js': resolveLibPath('@tensorflow/tfjs/dist/tf.min.js', '@tensorflow/tfjs/dist/tf.min.js'),
    '/libs/coco-ssd.min.js': resolveLibPath('@tensorflow-models/coco-ssd/dist/coco-ssd.min.js', '@tensorflow-models/coco-ssd/dist/coco-ssd.min.js'),
    '/libs/mobilenet.min.js': resolveLibPath('@tensorflow-models/mobilenet/dist/mobilenet.min.js', '@tensorflow-models/mobilenet/dist/mobilenet.min.js'),
    '/libs/hls.min.js': resolveLibPath('hls.js/dist/hls.min.js', 'hls.js/dist/hls.min.js'),
    '/libs/heic2any.min.js': resolveLibPath('heic2any/dist/heic2any.min.js', 'heic2any/dist/heic2any.min.js'),
    '/libs/libheif.js': resolveLibPath('libheif-js/libheif-wasm/libheif.js', 'libheif-js/libheif-wasm/libheif.js'),
    '/libs/libheif.wasm': resolveLibPath('libheif-js/libheif-wasm/libheif.wasm', 'libheif-js/libheif-wasm/libheif.wasm')
};

Object.entries(LOCAL_LIBS).forEach(([route, filePath]) => {
    app.get(route, (req, res) => {
        if (!fs.existsSync(filePath)) {
            return res.status(404).send(`File library tidak ditemukan: ${filePath}. Jalankan "npm install" terlebih dahulu.`);
        }
        res.sendFile(filePath);
    });
});

// ==========================================
// 1. UPLOAD DATASET, CACHE VEKTOR & FILE VIDEO
// ==========================================
const datasetStorage = multer.diskStorage({
    destination: (req, file, cb) => {
        const validCats = ['people', 'couriers', 'animals', 'objects'];
        const category = validCats.includes(req.body.category) ? req.body.category : 'people';
        const cleanName = (req.body.name || '').trim().replace(/[^a-zA-Z0-9 _-]/g, '');
        if (!cleanName) return cb(new Error('Nama target tidak valid.'));
        const targetDir = path.join(DATASETS_DIR, category, cleanName);
        if (!fs.existsSync(targetDir)) fs.mkdirSync(targetDir, { recursive: true });
        cb(null, targetDir);
    },
    filename: (req, file, cb) => {
        const ext = path.extname(file.originalname) || '.jpg';
        cb(null, `${Date.now()}-${Math.round(Math.random() * 1e6)}${ext}`);
    }
});

const videoStorage = multer.diskStorage({
    destination: (req, file, cb) => cb(null, UPLOADS_DIR),
    filename: (req, file, cb) => {
        const cleanName = file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_');
        cb(null, `${Date.now()}_${cleanName}`);
    }
});

const uploadDataset = multer({
    storage: datasetStorage,
    limits: { fileSize: 15 * 1024 * 1024, files: 150 },
    fileFilter: (req, file, cb) => {
        if (!file.mimetype || !file.mimetype.startsWith('image/')) {
            return cb(new Error('Hanya file gambar (JPG/PNG/WebP) yang diperbolehkan.'));
        }
        cb(null, true);
    }
});
const uploadVideo = multer({
    storage: videoStorage,
    limits: { fileSize: 1024 * 1024 * 1024 },
    fileFilter: (req, file, cb) => {
        if (file.mimetype && !/^(video\/|application\/octet-stream)/.test(file.mimetype)) {
            return cb(new Error('File yang diunggah bukan video.'));
        }
        cb(null, true);
    }
});

app.post('/api/register', uploadDataset.array('photos', 150), (req, res) => {
    const validCats = ['people', 'couriers', 'animals', 'objects'];
    const category = validCats.includes(req.body.category) ? req.body.category : 'people';
    const cleanName = (req.body.name || '').trim().replace(/[^a-zA-Z0-9 _-]/g, '');

    if (!cleanName || !req.files || req.files.length === 0) {
        return res.status(400).json({ error: 'Nama target dan minimal 1 foto wajib diisi.' });
    }

    const savedFolder = path.join(DATASETS_DIR, category, cleanName);
    res.json({
        message: `Berhasil mendaftarkan "${cleanName}" (${req.files.length} foto).`,
        category,
        name: cleanName,
        savedFolder,
        files: req.files.map(f => f.filename)
    });
});

app.post('/api/upload-video', uploadVideo.single('video'), (req, res) => {
    if (!req.file) return res.status(400).json({ error: 'File video tidak ditemukan.' });
    res.json({ videoUrl: `/uploads/${req.file.filename}`, videoName: req.file.originalname });
});

// ==========================================
// 2a. SCAN JARINGAN — deteksi CCTV/DVR via port + ONVIF
// ==========================================
const SCAN_PORTS = [
    21, 22, 23, 53, 80, 135, 139, 443, 445, 554, 631, 1433, 1720, 3306,
    3389, 5060, 5432, 5555, 5900, 6379, 7000, 7547, 8000, 8008, 8080,
    8081, 8291, 8443, 8554, 8728, 8888, 9000, 9100, 27017, 34567,
    37777, 62078, 9200
];
const SCAN_TIMEOUT_MS = 700;
const ONVIF_TIMEOUT_MS = 4000;

const PORT_LABELS = {
    21: 'FTP', 22: 'SSH', 23: 'Telnet', 53: 'DNS', 80: 'HTTP/Web',
    135: 'RPC Windows', 139: 'NetBIOS Windows', 443: 'HTTPS',
    445: 'SMB/Windows', 554: 'RTSP', 631: 'Printer IPP', 1433: 'MSSQL',
    1720: 'H.323', 3306: 'MySQL', 3389: 'Remote Desktop', 5060: 'SIP/VoIP',
    5432: 'PostgreSQL', 5555: 'ADB Android', 5900: 'VNC', 6379: 'Redis',
    7000: 'AirPlay/Apple', 7547: 'TR-069 Router', 8000: 'Web/Dahua SDK',
    8008: 'Chromecast', 8080: 'HTTP Alt', 8081: 'HTTP', 8291: 'MikroTik',
    8443: 'HTTPS Alt', 8554: 'RTSP', 8728: 'MikroTik API', 8888: 'HTTP/Jupyter',
    9000: 'Web/Portainer', 9100: 'Printer', 27017: 'MongoDB',
    34567: 'XMEye/DVR', 37777: 'Dahua DVR', 62078: 'Apple Device Sync',
    9200: 'Elasticsearch'
};

// Peta vendor berdasarkan 3 octet pertama MAC (OUI) — perkiraan, bukan kepastian
const OUI_VENDORS = {
    '00:1a:11': 'Google', '3c:5a:b4': 'Google', 'f4:f5:d8': 'Google', '54:60:09': 'TP-Link',
    '50:c7:bf': 'TP-Link', 'c0:4a:00': 'TP-Link', 'b0:95:75': 'TP-Link', '1c:3b:f3': 'TP-Link',
    'b8:27:eb': 'Raspberry Pi', 'dc:a6:32': 'Raspberry Pi', 'e4:5f:01': 'Raspberry Pi',
    '28:6c:07': 'Xiaomi', '34:ce:00': 'Xiaomi', '50:8f:4c': 'Xiaomi', '64:09:80': 'Xiaomi',
    '78:11:dc': 'Xiaomi', '9c:99:a0': 'Xiaomi', 'ac:c1:ee': 'Xiaomi', 'f0:b4:29': 'Xiaomi',
    'f8:a4:5f': 'Xiaomi', '00:25:68': 'Huawei', '28:6e:d4': 'Huawei', '34:6b:d3': 'Huawei',
    '44:55:c3': 'Huawei', '54:89:98': 'Huawei', '60:19:95': 'Huawei', '78:02:f8': 'Huawei',
    'e0:24:7f': 'Huawei', 'f4:8b:7f': 'Huawei', '00:07:ab': 'Samsung', '08:66:98': 'Samsung',
    '14:49:e0': 'Samsung', '20:0c:c8': 'Samsung', '50:01:bb': 'Samsung', '78:25:ad': 'Samsung',
    'a0:07:98': 'Samsung', 'c0:97:27': 'Samsung', 'e8:50:8b': 'Samsung', 'f8:04:2e': 'Samsung',
    '3c:22:fb': 'Apple', 'a4:83:e7': 'Apple', 'f0:18:98': 'Apple', '70:3e:ac': 'Apple',
    'ac:bc:32': 'Apple', 'd0:03:4b': 'Apple', 'e0:66:78': 'Apple', 'f4:d4:f3': 'Apple',
    '14:98:77': 'Apple', '20:a6:cd': 'Apple', '24:1e:eb': 'Apple', '28:6a:ba': 'Apple',
    '30:35:ad': 'Apple', '34:36:3b': 'Apple', '40:30:04': 'Apple', '44:00:10': 'Apple',
    '48:45:20': 'Apple', '4c:20:b8': 'Apple', '50:ed:3c': 'Apple', '58:b0:35': 'Apple',
    '5c:f9:38': 'Apple', '60:33:4b': 'Apple', '64:9a:be': 'Apple', '68:64:4b': 'Apple',
    '6c:40:08': 'Apple', '70:cd:0d': 'Apple', '74:e1:b6': 'Apple', '78:7b:8a': 'Apple',
    '7c:1d:d9': 'Apple', '80:be:05': 'Apple', '84:38:35': 'Apple', '88:66:5a': 'Apple',
    '8c:85:90': 'Apple', '90:27:e5': 'Apple', '94:e9:79': 'Apple', '98:01:a7': 'Apple',
    '9c:04:eb': 'Apple', 'a0:99:9b': 'Apple', 'a8:bb:cf': 'Apple', 'ac:87:a3': 'Apple',
    'b0:19:c6': 'Apple', 'b8:41:a4': 'Apple', 'bc:89:a6': 'Apple', 'c0:63:94': 'Apple',
    'c4:2c:03': 'Apple', 'c8:3c:85': 'Apple', 'cc:08:fb': 'Apple', 'd0:81:7a': 'Apple',
    'd4:f5:47': 'Apple', 'd8:30:62': 'Apple', 'dc:a9:04': 'Apple', 'e0:ac:cb': 'Apple',
    'e4:25:e7': 'Apple', 'e8:06:88': 'Apple', 'ec:35:86': 'Apple', 'f4:5c:89': 'Apple',
    'f8:1e:df': 'Apple', 'fc:25:3f': 'Apple', '3c:ef:8c': 'Dahua', '90:02:a9': 'Dahua',
    '44:19:b6': 'Hikvision', 'c0:56:e3': 'Hikvision', '54:c4:15': 'Hikvision',
    'e0:50:8b': 'Hikvision/Generic', '00:12:17': 'TVT', '9c:a8:74': 'Uniview',
    'ac:f1:df': 'Uniview', '54:ef:44': 'XMEye/Dahua OEM', 'd8:0d:17': 'Axis',
    '00:40:8c': 'Axis', 'b8:a4:4f': 'Axis', '00:80:2a': 'NVIDIA/Jetson',
    '00:04:4b': '3Com', '00:50:56': 'VMware', '08:00:27': 'VirtualBox',
    '52:54:00': 'QEMU/KVM', '00:15:5d': 'Hyper-V'
};

function localScanSubnets() {
    const bases = new Set();
    const ifaces = os.networkInterfaces();
    for (const name of Object.keys(ifaces)) {
        for (const info of ifaces[name] || []) {
            if (info.family !== 'IPv4' || info.internal) continue;
            const parts = info.address.split('.').map(Number);
            if (parts.length !== 4) continue;
            const [a, b] = parts;
            if (a === 10 || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)) {
                bases.add(`${a}.${b}.${parts[2]}.`);
            }
        }
    }
    return [...bases];
}

function probeTcpPort(host, port, timeoutMs) {
    return new Promise((resolve) => {
        const sock = new net.Socket();
        let done = false;
        const finish = (ok) => {
            if (done) return;
            done = true;
            try { sock.destroy(); } catch (e) {}
            resolve(ok);
        };
        sock.setTimeout(timeoutMs);
        sock.once('connect', () => finish(true));
        sock.once('timeout', () => finish(false));
        sock.once('error', () => finish(false));
        try { sock.connect(port, host); } catch (e) { finish(false); }
    });
}

async function mapLimit(items, limit, fn) {
    const results = new Array(items.length);
    let idx = 0;
    async function worker() {
        while (idx < items.length) {
            const i = idx++;
            results[i] = await fn(items[i], i);
        }
    }
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
    return results;
}

function xmlTag(xml, tag) {
    const m = xml.match(new RegExp(`<${tag}[^>]*>([\\s\\S]*?)</${tag}>`, 'i'));
    return m ? m[1].trim() : '';
}

async function onvifSoap(url, body) {
    const { data } = await axios.post(url, body, {
        timeout: ONVIF_TIMEOUT_MS,
        headers: { 'Content-Type': 'text/xml; charset=utf-8' },
        responseType: 'text',
        validateStatus: () => true,
        maxContentLength: 1024 * 1024
    });
    return typeof data === 'string' ? data : '';
}

const ONVIF_ENV = '<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tds="http://www.onvif.org/ver10/device/wsdl" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" xmlns:tt="http://www.onvif.org/ver10/schema">';

async function probeOnvif(ip, port) {
    const base = `http://${ip}:${port}`;
    const paths = [`${base}/onvif/device_service`, `${base}/onvif/services`];
    let deviceUrl = null;
    let deviceXml = '';

    // 1) GetDeviceInformation — identifikasi merek/model/firmware
    for (const p of paths) {
        try {
            const xml = await onvifSoap(p, `${ONVIF_ENV}<s:Body><tds:GetDeviceInformation/></s:Body></s:Envelope>`);
            if (xml && xmlTag(xml, 'tds:Manufacturer')) { deviceUrl = p; deviceXml = xml; break; }
        } catch (e) {}
    }
    if (!deviceUrl) return null;

    const info = {
        manufacturer: xmlTag(deviceXml, 'tds:Manufacturer'),
        model: xmlTag(deviceXml, 'tds:Model'),
        firmware: xmlTag(deviceXml, 'tds:FirmwareVersion') || xmlTag(deviceXml, 'tds:SerialNumber')
    };

    // 2) GetCapabilities → cari XAddr media service
    let mediaUrl = null;
    try {
        const capXml = await onvifSoap(deviceUrl, `${ONVIF_ENV}<s:Body><tds:GetCapabilities><tds:Category>All</tds:Category></tds:GetCapabilities></s:Body></s:Envelope>`);
        const xaddrs = [...capXml.matchAll(/<tds:XAddr>([^<]+)<\/tds:XAddr>/g)].map(m => m[1]);
        mediaUrl = xaddrs.find(x => /media/i.test(x)) || xaddrs[0] || null;
        if (mediaUrl && mediaUrl.startsWith('/')) mediaUrl = base + mediaUrl;
        if (mediaUrl && !/^https?:\/\//i.test(mediaUrl)) mediaUrl = `http://${ip}:${port}${mediaUrl.startsWith('/') ? '' : '/'}${mediaUrl}`;
    } catch (e) {}

    // 3) GetProfiles → token profil
    let profileToken = null;
    if (mediaUrl) {
        try {
            const profXml = await onvifSoap(mediaUrl, `${ONVIF_ENV}<s:Body><trt:GetProfiles/></s:Body></s:Envelope>`);
            profileToken = xmlTag(profXml, 'tt:token') || (profXml.match(/<trt:Profiles[\s\S]*?<tt:token>([^<]+)/) || [])[1] || null;
        } catch (e) {}
    }

    // 4) GetStreamUri → URL RTSP siap pakai
    let rtspUrl = null;
    if (mediaUrl && profileToken) {
        try {
            const uriXml = await onvifSoap(mediaUrl, `${ONVIF_ENV}<s:Body><trt:GetStreamUri><trt:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream><tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></trt:StreamSetup><trt:ProfileToken>${profileToken}</trt:ProfileToken></trt:GetStreamUri></s:Body></s:Envelope>`);
            rtspUrl = xmlTag(uriXml, 'tt:Uri') || null;
        } catch (e) {}
    }

    return { ...info, rtspUrl };
}

// Ambil tabel ARP untuk mapping IP → MAC (vendor OUI)
function getArpTable() {
    return new Promise((resolve) => {
        execFile('arp', ['-a'], { timeout: 5000, windowsHide: true }, (err, stdout) => {
            const map = {};
            if (!err && stdout) {
                for (const line of String(stdout).split(/\r?\n/)) {
                    const m = line.match(/(\d{1,3}(?:\.\d{1,3}){3})\s+([0-9a-fA-F]{2}(?:[-:][0-9a-fA-F]{2}){5})/);
                    if (m) map[m[1]] = m[2].toLowerCase().replace(/-/g, ':');
                }
            }
            resolve(map);
        });
    });
}

// Tebak tipe perangkat & info "bisa disambung" dari port terbuka + ONVIF + vendor
function classifyDevice(openPorts, onvif, vendor) {
    const has = (...ps) => ps.some(p => openPorts.includes(p));
    const cctvPorts = [554, 8554, 37777, 34567];
    let type = 'Perangkat Tidak Dikenal';
    let connect = 'Tidak ada layanan yang bisa disambung';

    if (onvif || has(...cctvPorts) || (has(8000) && has(554))) {
        type = 'CCTV / DVR / NVR';
        connect = (onvif && onvif.rtspUrl)
            ? '✅ Bisa disambung — URL RTSP dari ONVIF siap pakai'
            : has(554) || has(8554)
                ? '✅ Kemungkinan bisa disambung via RTSP (perlu URL/path)'
                : '⚠️ ONVIF aktif — perlu URL RTSP manual';
    } else if (has(8008, 8009)) {
        type = 'Smart TV / Streaming Device';
        connect = '⚠️ Bisa diakses via Google Cast (bukan sumber video langsung)';
    } else if (has(9100) || has(515, 631)) {
        type = 'Printer';
        connect = '⚠️ Bisa digunakan untuk printing jaringan';
    } else if (has(445, 139, 135, 3389)) {
        type = 'PC / Laptop (Windows/Linux)';
        connect = has(3389)
            ? '✅ Bisa disambung — Remote Desktop (RDP) terbuka'
            : has(445)
                ? '✅ Bisa disambung — file sharing (SMB) terbuka'
                : '⚠️ Terbuka port sistem — cek manual';
    } else if (has(62078) || has(7000) || /apple/i.test(vendor || '')) {
        type = 'Perangkat Apple (iPhone/iPad/Mac/Apple TV)';
        connect = '⚠️ Tidak bisa dijadikan sumber video CCTV';
    } else if (has(5060)) {
        type = 'Perangkat VoIP / Telepon IP';
        connect = '⚠️ Layanan telepon — bukan sumber video';
    } else if (has(7547, 8291, 8728) || (has(23) && !has(80, 443))) {
        type = 'Router / Perangkat Jaringan';
        connect = '⚠️ Web admin / API terbuka — bukan sumber video';
    } else if (has(3306, 5432, 1433, 6379, 27017, 9200)) {
        type = 'Server / Database';
        connect = '⚠️ Port database terbuka — bukan sumber video';
    } else if (has(80, 443, 8080, 8081, 8443, 8888, 9000)) {
        type = 'Perangkat Web / IoT / Router';
        connect = '⚠️ Bisa dibuka via browser — bukan sumber video langsung';
    } else if (has(22)) {
        type = 'Linux / Server / Embedded';
        connect = '⚠️ SSH terbuka — bukan sumber video';
    } else {
        type = 'Perangkat Jaringan Lainnya';
        connect = '⚠️ Tidak dikenali — tidak bisa disambung sebagai sumber';
    }
    return { type, connect };
}

app.get('/api/network/scan', async (req, res) => {
    try {
        const subnets = localScanSubnets();
        if (subnets.length === 0) {
            return res.json({ devices: [], error: 'Tidak ada subnet privat yang terdeteksi di PC ini.' });
        }

        const hosts = [];
        for (const base of subnets.slice(0, 3)) {
            for (let i = 1; i <= 254; i++) hosts.push(`${base}${i}`);
        }

        // Fase 1: probe ringan — cari host yang HIDUP (port umum saja).
        // Dibatasi agar tidak membanjiri stack jaringan (ratusan socket paralel = gagal semua).
        const QUICK_PORTS = [80, 443, 554, 445, 22, 23, 8080, 8000, 3389, 9100];
        const quickResults = await mapLimit(hosts, 100, async (host) => {
            const open = [];
            await Promise.all(QUICK_PORTS.map(async (p) => {
                if (await probeTcpPort(host, p, SCAN_TIMEOUT_MS)) open.push(p);
            }));
            return open.length ? { host, open } : null;
        });
        const aliveQuick = quickResults.filter(Boolean);

        // Fase 2: untuk host yang hidup saja, scan port lengkap (sisanya)
        const REST_PORTS = SCAN_PORTS.filter(p => !QUICK_PORTS.includes(p));
        const alive = await mapLimit(aliveQuick, 30, async (d) => {
            const extra = [];
            // batch 8 port sekaligus agar tidak terlalu banyak socket per host
            for (let i = 0; i < REST_PORTS.length; i += 8) {
                const batch = REST_PORTS.slice(i, i + 8);
                await Promise.all(batch.map(async (p) => {
                    if (await probeTcpPort(d.host, p, SCAN_TIMEOUT_MS)) extra.push(p);
                }));
            }
            return { host: d.host, open: [...d.open, ...extra].sort((a, b) => a - b) };
        });

        // Fase 2: mapping MAC via ARP + probing ONVIF untuk host dengan port web
        const [arpMap, onvifResults] = await Promise.all([
            getArpTable(),
            mapLimit(
                alive.filter(d => d.open.some(p => [80, 8000, 8080, 443].includes(p))).slice(0, 40),
                8,
                async (d) => {
                    const webPort = [80, 8000, 8080, 443].find(p => d.open.includes(p));
                    let onvif = null;
                    try { onvif = await probeOnvif(d.host, webPort); } catch (e) {}
                    return { host: d.host, onvif };
                }
            )
        ]);
        const onvifMap = {};
        onvifResults.forEach(r => { if (r.onvif) onvifMap[r.host] = r.onvif; });

        // Fase 3: klasifikasi tiap perangkat yang online
        const aliveIps = new Set(alive.map(d => d.host));
        const devices = alive.map(d => {
            const mac = arpMap[d.host] || null;
            const vendor = mac ? (OUI_VENDORS[mac.slice(0, 8)] || null) : null;
            const onvif = onvifMap[d.host] || null;
            const { type, connect } = classifyDevice(d.open, onvif, vendor);
            return {
                ip: d.host,
                mac,
                vendor,
                type,
                connect,
                ports: d.open,
                portsLabel: d.open.map(p => `${p} (${PORT_LABELS[p] || 'unknown'})`).join(', '),
                onvif,
                rtspUrl: (onvif && onvif.rtspUrl) || (d.open.includes(554) ? `rtsp://${d.host}:554/` : (d.open.includes(8554) ? `rtsp://${d.host}:8554/` : null))
            };
        });

        // Host yang terlihat di tabel ARP tapi semua port TCP tertutup/terfilter
        // (HP, laptop dengan firewall, IoT) — tetap ditampilkan sebagai "online"
        const subnetBases = subnets.slice(0, 3);
        for (const ip of Object.keys(arpMap)) {
            if (aliveIps.has(ip)) continue;
            if (!subnetBases.some(base => ip.startsWith(base))) continue;
            const mac = arpMap[ip];
            if (/^ff:ff:ff:ff:ff:ff$/i.test(mac || '')) continue; // broadcast, bukan perangkat
            const vendor = mac ? (OUI_VENDORS[mac.slice(0, 8)] || null) : null;
            devices.push({
                ip,
                mac,
                vendor,
                type: 'Online — Port Tertutup/Terfilter',
                connect: '⚠️ Terlihat di jaringan tapi tidak ada port TCP terbuka (firewall/HP). Tidak bisa disambung.',
                ports: [],
                portsLabel: '(tidak ada port terbuka)',
                onvif: null,
                rtspUrl: null,
                viaArp: true
            });
        }

        // Urutkan: CCTV/DVR dulu, lalu berdasarkan jumlah port terbuka
        const typeOrder = { 'CCTV / DVR / NVR': 0 };
        devices.sort((a, b) =>
            (typeOrder[a.type] ?? 1) - (typeOrder[b.type] ?? 1) ||
            b.ports.length - a.ports.length
        );

        res.json({ devices, scannedHosts: hosts.length, onlineCount: devices.length, subnets });
    } catch (e) {
        res.status(500).json({ devices: [], error: e.message });
    }
});

app.get('/api/datasets', (req, res) => {
    const readCategory = (cat) => {
        const dirPath = path.join(DATASETS_DIR, cat);
        if (!fs.existsSync(dirPath)) return [];
        return fs.readdirSync(dirPath)
            .filter(item => fs.statSync(path.join(dirPath, item)).isDirectory())
            .map(name => {
                const folder = path.join(dirPath, name);
                const images = fs.readdirSync(folder).filter(f => /\.(jpg|jpeg|png|webp)$/i.test(f));
                return { name, folderPath: folder, images };
            })
            .filter(entry => entry.images.length > 0);
    };

    res.json({
        basePath: DATASETS_DIR,
        vectorsFile: VECTORS_CACHE_FILE,
        people: readCategory('people'),
        couriers: readCategory('couriers'),
        animals: readCategory('animals'),
        objects: readCategory('objects')
    });
});

app.delete('/api/datasets/:category/:name/:filename', (req, res) => {
    const validCats = ['people', 'couriers', 'animals', 'objects'];
    const { category, name, filename } = req.params;
    if (!validCats.includes(category)) {
        return res.status(400).json({ error: 'Kategori tidak valid.' });
    }
    const cleanName = path.basename(name);
    const cleanFile = path.basename(filename);
    const targetDir = path.join(DATASETS_DIR, category, cleanName);
    const filePath = path.join(targetDir, cleanFile);

    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
    if (fs.existsSync(targetDir) && fs.readdirSync(targetDir).length === 0) {
        fs.rmSync(targetDir, { recursive: true, force: true });
    }
    if (fs.existsSync(VECTORS_CACHE_FILE)) {
        try {
            const vecs = JSON.parse(fs.readFileSync(VECTORS_CACHE_FILE, 'utf8'));
            delete vecs[`${category}/${cleanName}/${cleanFile}`];
            fs.writeFileSync(VECTORS_CACHE_FILE, JSON.stringify(vecs));
        } catch (e) {}
    }
    res.json({ message: `File "${cleanFile}" dihapus dari ${targetDir}.` });
});

app.delete('/api/datasets/:category/:name', (req, res) => {
    const validCats = ['people', 'couriers', 'animals', 'objects'];
    const { category, name } = req.params;
    if (!validCats.includes(category)) {
        return res.status(400).json({ error: 'Kategori tidak valid.' });
    }
    const cleanName = path.basename(name);
    const targetDir = path.join(DATASETS_DIR, category, cleanName);
    if (fs.existsSync(targetDir)) {
        fs.rmSync(targetDir, { recursive: true, force: true });
    }
    // Bersihkan juga assignasi grup dataset terkait
    try {
        const groups = getDatasetGroupsData();
        const key = `${category}|${cleanName}`;
        if (groups[key]) {
            delete groups[key];
            saveDatasetGroupsData(groups);
        }
    } catch (e) {}
    if (fs.existsSync(VECTORS_CACHE_FILE)) {
        try {
            const vecs = JSON.parse(fs.readFileSync(VECTORS_CACHE_FILE, 'utf8'));
            const prefix = `${category}/${cleanName}/`;
            Object.keys(vecs).forEach(k => {
                if (k.startsWith(prefix)) delete vecs[k];
            });
            fs.writeFileSync(VECTORS_CACHE_FILE, JSON.stringify(vecs));
        } catch (e) {}
    }
    res.json({ message: `Dataset "${cleanName}" berhasil dihapus dari ${targetDir}.` });
});

app.get('/api/vectors', (req, res) => {
    if (!fs.existsSync(VECTORS_CACHE_FILE)) return res.json({});
    try {
        res.json(JSON.parse(fs.readFileSync(VECTORS_CACHE_FILE, 'utf8')));
    } catch (e) {
        res.json({});
    }
});

app.post('/api/vectors', (req, res) => {
    const incoming = req.body && req.body.vectors;
    if (!incoming || typeof incoming !== 'object') {
        return res.status(400).json({ error: 'Payload vektor tidak valid.' });
    }
    let existing = {};
    if (fs.existsSync(VECTORS_CACHE_FILE)) {
        try { existing = JSON.parse(fs.readFileSync(VECTORS_CACHE_FILE, 'utf8')); } catch (e) {}
    }
    const merged = { ...existing, ...incoming };
    fs.writeFileSync(VECTORS_CACHE_FILE, JSON.stringify(merged));
    res.json({ saved: Object.keys(incoming).length, vectorsFile: VECTORS_CACHE_FILE });
});

// ===== Grup Dataset (tag opsional per target, mis. "Keluarga", "Tamu") =====
function getDatasetGroupsData() {
    if (!fs.existsSync(DATASET_GROUPS_FILE)) return {};
    try {
        const parsed = JSON.parse(fs.readFileSync(DATASET_GROUPS_FILE, 'utf8'));
        return (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) ? parsed : {};
    } catch (e) {
        return {};
    }
}

function saveDatasetGroupsData(data) {
    fs.writeFileSync(DATASET_GROUPS_FILE, JSON.stringify(data, null, 2));
}

app.get('/api/dataset-groups', (req, res) => {
    const assignments = getDatasetGroupsData();
    const groups = [...new Set(Object.values(assignments).filter(Boolean))].sort((a, b) => a.localeCompare(b));
    res.json({ assignments, groups });
});

app.post('/api/dataset-groups', (req, res) => {
    const validCats = ['people', 'couriers', 'animals', 'objects'];
    const { category, name, group } = req.body || {};
    if (!validCats.includes(category)) {
        return res.status(400).json({ error: 'Kategori tidak valid.' });
    }
    const cleanName = String(name || '').trim().replace(/[^a-zA-Z0-9 _-]/g, '');
    if (!cleanName) {
        return res.status(400).json({ error: 'Nama target tidak valid.' });
    }
    const cleanGroup = String(group || '').trim().replace(/[^\w \-.]/g, '').replace(/\s+/g, ' ').slice(0, 60);

    const assignments = getDatasetGroupsData();
    const key = `${category}|${cleanName}`;
    if (cleanGroup) {
        assignments[key] = cleanGroup;
    } else {
        delete assignments[key];
    }
    saveDatasetGroupsData(assignments);
    res.json({ ok: true, key, group: cleanGroup || null });
});

// ==========================================
// 2. MANAJEMEN PROFIL KAMERA & AUTO-CONNECT
// ==========================================
function getCamerasData() {
    if (!fs.existsSync(CAMERAS_FILE)) {
        return { autoConnectId: '', cameras: [] };
    }
    try {
        const parsed = JSON.parse(fs.readFileSync(CAMERAS_FILE, 'utf8'));
        return {
            autoConnectId: parsed.autoConnectId || '',
            cameras: Array.isArray(parsed.cameras) ? parsed.cameras : []
        };
    } catch (e) {
        return { autoConnectId: '', cameras: [] };
    }
}

function saveCamerasData(data) {
    fs.writeFileSync(CAMERAS_FILE, JSON.stringify(data, null, 2));
}

app.get('/api/cameras', (req, res) => {
    res.json(getCamerasData());
});

app.post('/api/cameras', (req, res) => {
    const { id, name, rtspUrl, autoConnect } = req.body || {};
    if (!name || !rtspUrl) {
        return res.status(400).json({ error: 'Nama kamera dan URL RTSP wajib diisi.' });
    }
    const data = getCamerasData();
    const camId = id || `cam_${Date.now()}`;
    const existingIdx = data.cameras.findIndex(c => c.id === camId || c.name.toLowerCase() === name.trim().toLowerCase());

    const camEntry = {
        id: camId,
        name: name.trim(),
        rtspUrl: rtspUrl.trim()
    };

    if (existingIdx >= 0) {
        camEntry.id = data.cameras[existingIdx].id;
        data.cameras[existingIdx] = camEntry;
    } else {
        data.cameras.push(camEntry);
    }

    if (autoConnect === true) {
        data.autoConnectId = camEntry.id;
    } else if (autoConnect === false && data.autoConnectId === camEntry.id) {
        data.autoConnectId = '';
    }

    saveCamerasData(data);
    res.json({ message: `Kamera "${camEntry.name}" tersimpan.`, camera: camEntry, data });
});

app.delete('/api/cameras/:id', (req, res) => {
    const data = getCamerasData();
    data.cameras = data.cameras.filter(c => c.id !== req.params.id);
    if (data.autoConnectId === req.params.id) {
        data.autoConnectId = '';
    }
    saveCamerasData(data);
    res.json({ message: 'Kamera dihapus.', data });
});

// ==========================================
// 3. BRIDGE STREAMING (CCTV V380 RTSP & YOUTUBE)
// ==========================================
let activeFfmpeg = null;
let activeStreamInfo = { active: false, source: '' };
let activeVodFfmpeg = null;
let activeVodDir = null;

function stopYtVodStream() {
    if (activeVodFfmpeg) {
        try { activeVodFfmpeg.kill('SIGKILL'); } catch (e) {}
        activeVodFfmpeg = null;
    }
    if (activeVodDir && fs.existsSync(activeVodDir)) {
        try { fs.rmSync(activeVodDir, { recursive: true, force: true }); } catch (e) {}
    }
    activeVodDir = null;
}

function stopFfmpegStream() {
    stopYtVodStream();
    if (activeFfmpeg) {
        try { activeFfmpeg.kill('SIGKILL'); } catch (e) {}
        activeFfmpeg = null;
    }
    activeStreamInfo = { active: false, source: '' };
    if (fs.existsSync(HLS_DIR)) {
        fs.readdirSync(HLS_DIR).forEach(file => {
            try { fs.unlinkSync(path.join(HLS_DIR, file)); } catch (e) {}
        });
    }
}

function startFfmpegHlsBridge(inputUrl, isRtsp, extraPayload, res, timeoutMsg) {
    stopFfmpegStream();

    const playlistPath = path.join(HLS_DIR, 'stream.m3u8');
    const ffmpegArgs = [];
    if (isRtsp) {
        ffmpegArgs.push('-rtsp_transport', 'tcp');
    }
    ffmpegArgs.push(
        '-fflags', 'nobuffer',
        '-i', inputUrl,
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-tune', 'zerolatency',
        '-an',
        '-f', 'hls',
        '-hls_time', '1',
        '-hls_list_size', '3',
        '-hls_flags', 'delete_segments+append_list',
        playlistPath
    );

    try {
        activeFfmpeg = spawn(ffmpegPath, ffmpegArgs, { stdio: ['ignore', 'ignore', 'pipe'] });
        if (activeFfmpeg.stderr) {
            activeFfmpeg.stderr.on('data', () => {});
        }
        activeStreamInfo = { active: true, source: extraPayload.cameraName || inputUrl };
    } catch (err) {
        return res.status(500).json({ error: 'Gagal menjalankan binary FFmpeg otomatis.' });
    }

    let responded = false;
    activeFfmpeg.on('error', () => {
        if (!responded) {
            responded = true;
            res.status(500).json({ error: 'Gagal menjalankan FFmpeg.' });
        }
    });

    activeFfmpeg.on('close', () => {
        activeStreamInfo.active = false;
    });

    let attempts = 0;
    const checkInterval = setInterval(() => {
        attempts++;
        if (fs.existsSync(playlistPath)) {
            clearInterval(checkInterval);
            if (!responded) {
                responded = true;
                res.json({ streamUrl: '/hls/stream.m3u8', ...extraPayload });
            }
        } else if (attempts >= 26) {
            clearInterval(checkInterval);
            stopFfmpegStream();
            if (!responded) {
                responded = true;
                res.status(504).json({ error: timeoutMsg });
            }
        }
    }, 500);
}

// Streaming VOD YouTube: ffmpeg me-remux URL googlevideo langsung ke HLS bertahap.
// Browser mulai memutar dalam hitungan detik; sisa video di-stream sambil jalan,
// tanpa menunggu download penuh. Segment tetap ada di disk sampai sumber diganti.
function startYtVodHls(videoUrl, audioUrl, title, res) {
    stopFfmpegStream();

    // Bersihkan sisa stream VOD lama
    try {
        fs.readdirSync(HLS_DIR).forEach(name => {
            if (!name.startsWith('vod_')) return;
            try { fs.rmSync(path.join(HLS_DIR, name), { recursive: true, force: true }); } catch (e) {}
        });
    } catch (e) {}

    const vodDir = path.join(HLS_DIR, `vod_${Date.now()}`);
    fs.mkdirSync(vodDir, { recursive: true });
    const playlistPath = path.join(vodDir, 'index.m3u8');

    const browserUA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
    // Header browser wajib ada di SETIAP input — googlevideo menolak (403) request tanpa UA/Referer
    const inputHeaders = ['-user_agent', browserUA, '-referer', 'https://www.youtube.com/'];
    const ffmpegArgs = [
        '-hide_banner', '-loglevel', 'error',
        '-fflags', '+genpts+nobuffer',
        ...inputHeaders, '-i', videoUrl
    ];
    if (audioUrl) {
        ffmpegArgs.push(...inputHeaders, '-i', audioUrl);
        ffmpegArgs.push('-map', '0:v:0', '-map', '1:a:0');
    } else {
        ffmpegArgs.push('-map', '0:v:0', '-map', '0:a:0?');
    }
    ffmpegArgs.push(
        '-c', 'copy',
        '-f', 'hls',
        '-hls_time', '2',
        '-hls_list_size', '0',
        '-hls_flags', 'independent_segments',
        playlistPath
    );

    try {
        activeVodFfmpeg = spawn(ffmpegPath, ffmpegArgs, { stdio: ['ignore', 'ignore', 'pipe'] });
        activeVodDir = vodDir;
        let stderrBuf = '';
        if (activeVodFfmpeg.stderr) {
            activeVodFfmpeg.stderr.on('data', d => {
                stderrBuf = (stderrBuf + d.toString()).slice(-4000);
            });
        }
        activeVodFfmpeg.on('close', () => { activeVodFfmpeg = null; });
    } catch (err) {
        return res.status(500).json({ error: 'Gagal menjalankan binary FFmpeg otomatis.' });
    }

    let responded = false;
    let attempts = 0;
    const checkInterval = setInterval(() => {
        attempts++;
        let segReady = false;
        try {
            segReady = fs.existsSync(playlistPath) &&
                fs.readdirSync(vodDir).some(f => f.endsWith('.ts'));
        } catch (e) {}
        if (segReady && !responded) {
            clearInterval(checkInterval);
            responded = true;
            res.json({
                isLive: false,
                hlsUrl: `/hls/${path.basename(vodDir)}/index.m3u8`,
                title,
                vodStream: true
            });
        } else if ((!activeVodFfmpeg || attempts >= 120) && !responded) {
            clearInterval(checkInterval);
            responded = true;
            const msg = activeVodFfmpeg === null && attempts < 120
                ? `FFmpeg berhenti sebelum stream siap. ${stderrBuf.slice(-300)}`.trim()
                : 'Timeout menyiapkan stream YouTube (2 menit).';
            stopYtVodStream();
            res.status(504).json({ error: msg });
        }
    }, 1000);
}

app.post('/api/cctv/start', (req, res) => {
    const { rtspUrl, cameraName } = req.body;
    if (!rtspUrl || !rtspUrl.startsWith('rtsp://')) {
        return res.status(400).json({ error: 'URL RTSP harus diawali dengan rtsp://' });
    }

    startFfmpegHlsBridge(
        rtspUrl,
        true,
        { cameraName: cameraName || 'CCTV V380' },
        res,
        'Timeout koneksi ke V380 RTSP. Cek IP kamera, port, atau aktifkan RTSP via ceshi.ini.'
    );
});

app.post('/api/cctv/stop', (req, res) => {
    stopFfmpegStream();
    res.json({ message: 'Stream dihentikan.' });
});

let ytDlpDownloadPromise = null;
async function ensureYtDlpBinary() {
    if (fs.existsSync(YTDLP_EXE_PATH)) {
        const stats = fs.statSync(YTDLP_EXE_PATH);
        if (stats.size > 2 * 1024 * 1024) {
            return YTDLP_EXE_PATH;
        }
        try { fs.unlinkSync(YTDLP_EXE_PATH); } catch (e) {}
    }

    if (ytDlpDownloadPromise) return ytDlpDownloadPromise;

    ytDlpDownloadPromise = (async () => {
        console.log('Mengunduh yt-dlp.exe otomatis ke folder proyek...');
        const tmpPath = `${YTDLP_EXE_PATH}.tmp`;
        const response = await axios({
            method: 'GET',
            url: 'https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe',
            responseType: 'stream',
            maxRedirects: 10,
            timeout: 120000
        });

        await new Promise((resolve, reject) => {
            const writer = fs.createWriteStream(tmpPath);
            response.data.on('error', (err) => {
                writer.destroy();
                reject(err);
            });
            response.data.pipe(writer);
            writer.on('finish', resolve);
            writer.on('error', err => {
                writer.destroy();
                reject(err);
            });
        });

        fs.renameSync(tmpPath, YTDLP_EXE_PATH);
        console.log('yt-dlp.exe siap digunakan di:', YTDLP_EXE_PATH);
        return YTDLP_EXE_PATH;
    })().finally(() => {
        ytDlpDownloadPromise = null;
    });

    return ytDlpDownloadPromise;
}

function runYtDlpInfo(binPath, ytUrl, extraArgs = []) {
    return new Promise((resolve, reject) => {
        const args = [
            '--dump-single-json', '--no-playlist', '--no-warnings',
            '--socket-timeout', '20', '--retries', '2',
            ...extraArgs,
            ytUrl
        ];
        const proc = spawn(binPath, args);
        let stdout = '';
        let stderr = '';
        const timer = setTimeout(() => {
            try { proc.kill('SIGKILL'); } catch (e) {}
            reject(new Error('Timeout membaca metadata video YouTube (60 detik).'));
        }, 60000);
        proc.stdout.on('data', d => { stdout += d.toString(); });
        proc.stderr.on('data', d => { stderr += d.toString(); });
        proc.on('error', err => { clearTimeout(timer); reject(err); });
        proc.on('close', code => {
            clearTimeout(timer);
            if (code !== 0) return reject(new Error(stderr.trim() || `yt-dlp keluar dengan kode ${code}`));
            try {
                resolve(JSON.parse(stdout));
            } catch (e) {
                reject(new Error('Gagal membaca metadata video YouTube.'));
            }
        });
    });
}

function downloadWithYtDlp(binPath, ytUrl, outputPath) {
    return new Promise((resolve, reject) => {
        const formatSelector =
            'bestvideo[ext=mp4][vcodec^=avc1][height<=720]+bestaudio[ext=m4a]/' +
            'best[ext=mp4][vcodec^=avc1][height<=720]/' +
            'bestvideo[height<=720]+bestaudio/' +
            'best';

        const args = [
            '--ffmpeg-location', ffmpegPath,
            '-f', formatSelector,
            '--merge-output-format', 'mp4',
            '--no-playlist',
            '--no-warnings',
            '-o', outputPath,
            ytUrl
        ];

        const proc = spawn(binPath, args);
        let stderr = '';
        const timer = setTimeout(() => {
            try { proc.kill('SIGKILL'); } catch (e) {}
            reject(new Error('Timeout mengunduh video YouTube (15 menit).'));
        }, 15 * 60 * 1000);
        proc.stderr.on('data', d => { stderr += d.toString(); });
        proc.on('error', err => { clearTimeout(timer); reject(err); });
        proc.on('close', code => {
            clearTimeout(timer);
            if (code === 0 && fs.existsSync(outputPath)) {
                resolve(outputPath);
            } else {
                reject(new Error(stderr.trim() || 'Gagal mengunduh stream YouTube.'));
            }
        });
    });
}

// Ambil URL stream langsung (tanpa download) — format "b" = video+audio digabung
function getYtDlpDirectUrl(binPath, ytUrl) {
    return new Promise((resolve, reject) => {
        const args = [
            '-g', '--no-playlist', '--no-warnings',
            '--socket-timeout', '20', '--retries', '2',
            '-f', 'b[height<=720]/b[height<=480]/b/best',
            ytUrl
        ];
        const proc = spawn(binPath, args);
        let stdout = '';
        let stderr = '';
        const timer = setTimeout(() => {
            try { proc.kill('SIGKILL'); } catch (e) {}
            reject(new Error('Timeout mengambil URL stream YouTube (60 detik).'));
        }, 60000);
        proc.stdout.on('data', d => { stdout += d.toString(); });
        proc.stderr.on('data', d => { stderr += d.toString(); });
        proc.on('error', err => { clearTimeout(timer); reject(err); });
        proc.on('close', code => {
            clearTimeout(timer);
            if (code !== 0) return reject(new Error(stderr.trim() || `yt-dlp -g keluar dengan kode ${code}`));
            const urls = stdout.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
            // Hanya pakai bila tepat 1 URL (format combined). Multi-URL = DASH terpisah, tidak bisa diputar langsung.
            if (urls.length !== 1 || !/^https?:\/\//i.test(urls[0])) {
                return reject(new Error('Format stream tidak tersedia untuk pemutaran langsung.'));
            }
            resolve(urls[0]);
        });
    });
}

// Ambil SEMUA URL stream (1 = combined, 2 = video+DASH audio) untuk format selector tertentu
function getYtDlpStreamUrls(binPath, ytUrl, formatSelector) {
    return new Promise((resolve, reject) => {
        const args = [
            '-g', '--no-playlist', '--no-warnings',
            '--socket-timeout', '20', '--retries', '2',
            '-f', formatSelector,
            ytUrl
        ];
        const proc = spawn(binPath, args);
        let stdout = '';
        let stderr = '';
        const timer = setTimeout(() => {
            try { proc.kill('SIGKILL'); } catch (e) {}
            reject(new Error('Timeout mengambil URL stream YouTube (60 detik).'));
        }, 60000);
        proc.stdout.on('data', d => { stdout += d.toString(); });
        proc.stderr.on('data', d => { stderr += d.toString(); });
        proc.on('error', err => { clearTimeout(timer); reject(err); });
        proc.on('close', code => {
            clearTimeout(timer);
            if (code !== 0) return reject(new Error(stderr.trim() || `yt-dlp -g keluar dengan kode ${code}`));
            const urls = stdout.split(/\r?\n/).map(s => s.trim()).filter(Boolean);
            if (urls.length < 1 || urls.length > 2 || urls.some(u => !/^https?:\/\//i.test(u))) {
                return reject(new Error('Format stream tidak tersedia untuk pemutaran langsung.'));
            }
            resolve(urls);
        });
    });
}

// Metadata dengan retry: client android mengatasi error "Sign in to confirm you're not a bot"
async function fetchYtMetaWithRetry(binPath, ytUrl) {
    try {
        return await runYtDlpInfo(binPath, ytUrl);
    } catch (firstErr) {
        console.warn('[YouTube] Metadata gagal, coba player_client=android:', firstErr.message);
        return await runYtDlpInfo(binPath, ytUrl, ['--extractor-args', 'youtube:player_client=android']);
    }
}

app.post('/api/youtube', async (req, res) => {
    const { url } = req.body || {};
    if (!url || !/^https?:\/\/(www\.|m\.)?(youtube\.com|youtu\.be)\//i.test(url.trim())) {
        return res.status(400).json({ error: 'Masukkan link YouTube yang valid (youtube.com atau youtu.be).' });
    }

    const cleanUrl = url.trim();
    const outFileName = `yt_${Date.now()}.mp4`;
    const outFilePath = path.join(UPLOADS_DIR, outFileName);

    try {
        const ytDlpBin = await ensureYtDlpBinary();
        const meta = await fetchYtMetaWithRetry(ytDlpBin, cleanUrl);
        const title = meta.title || 'Video YouTube';

        if (meta.is_live && meta.url) {
            return startFfmpegHlsBridge(
                meta.url,
                false,
                { isLive: true, title },
                res,
                'Timeout menghubungkan stream YouTube Live.'
            );
        }

        // Coba stream langsung dulu — jauh lebih cepat daripada download penuh.
        // Bila berhasil, browser memutar URL googlevideo langsung (tanpa file lokal).
        try {
            const directUrl = await getYtDlpDirectUrl(ytDlpBin, cleanUrl);
            console.log('[YouTube] Memakai direct stream URL untuk:', title);
            return res.json({
                isLive: false,
                videoUrl: directUrl,
                title,
                directStream: true
            });
        } catch (directErr) {
            console.warn('[YouTube] Direct stream tidak tersedia, coba streaming HLS:', directErr.message);
        }

        // Streaming HLS on-the-fly via ffmpeg: browser mulai play dalam hitungan detik,
        // tidak perlu menunggu download penuh. Mendukung DASH (video+audio terpisah).
        try {
            const streamUrls = await getYtDlpStreamUrls(
                ytDlpBin,
                cleanUrl,
                'bv*[ext=mp4][vcodec^=avc1][height<=720]+ba[ext=m4a]/' +
                'bv*[height<=720]+ba/' +
                'b[ext=mp4][vcodec^=avc1][height<=720]/' +
                'b[height<=720]/b[height<=480]/b/best'
            );
            const videoUrl = streamUrls[0];
            const audioUrl = streamUrls.length > 1 ? streamUrls[1] : null;
            console.log(`[YouTube] Streaming HLS (${audioUrl ? 'DASH v+a' : 'combined'}) untuk: ${title}`);
            return startYtVodHls(videoUrl, audioUrl, title, res);
        } catch (hlsErr) {
            console.warn('[YouTube] Streaming HLS gagal, fallback download penuh:', hlsErr.message);
        }

        await downloadWithYtDlp(ytDlpBin, cleanUrl, outFilePath);
        return res.json({
            isLive: false,
            videoUrl: `/uploads/${outFileName}`,
            title
        });
    } catch (err) {
        if (fs.existsSync(outFilePath)) {
            try { fs.unlinkSync(outFilePath); } catch (e) {}
        }
        return res.status(500).json({
            error: `Gagal memuat video YouTube: ${err.message}`
        });
    }
});

// ==========================================
// 4. KONFIGURASI PERINGATAN, TES EMAIL SMTP & TELEGRAM
// ==========================================
const defaultAlertConfig = {
    enabled: false,
    cooldownSeconds: 30,
    retentionDays: 7,
    triggers: {
        intruder: true,
        unknown: true,
        courier: true,
        animal: false,
        known: false
    },
    schedule: {
        enabled: false,
        startTime: '22:00',
        endTime: '06:00'
    },
    audio: {
        sirenEnabled: false,
        courierTtsEnabled: false,
        courierPhrase: 'Halo kurir, silakan letakkan paket di teras. Terima kasih.'
    },
    telegram: {
        enabled: false,
        botToken: '',
        chatId: '',
        botPassword: ''
    },
    email: {
        enabled: false,
        host: 'smtp.gmail.com',
        port: 587,
        user: '',
        pass: '',
        to: ''
    },
    whatsapp: {
        enabled: false,
        provider: 'fonnte',
        apiUrl: 'https://api.fonnte.com/send',
        apiKey: '',
        phone: ''
    }
};

function getAlertConfig() {
    if (!fs.existsSync(ALERT_CONFIG_FILE)) return defaultAlertConfig;
    try {
        const saved = JSON.parse(fs.readFileSync(ALERT_CONFIG_FILE, 'utf8'));
        return {
            ...defaultAlertConfig,
            ...saved,
            triggers: { ...defaultAlertConfig.triggers, ...(saved.triggers || {}) },
            schedule: { ...defaultAlertConfig.schedule, ...(saved.schedule || {}) },
            audio: { ...defaultAlertConfig.audio, ...(saved.audio || {}) },
            telegram: { ...defaultAlertConfig.telegram, ...(saved.telegram || {}) },
            email: { ...defaultAlertConfig.email, ...(saved.email || {}) },
            whatsapp: { ...defaultAlertConfig.whatsapp, ...(saved.whatsapp || {}) }
        };
    } catch (e) {
        return defaultAlertConfig;
    }
}

function saveAlertConfig(cfg) {
    fs.writeFileSync(ALERT_CONFIG_FILE, JSON.stringify(cfg, null, 2));
}

const SECRET_MASK = '__AI_CCTV_SECRET_MASK__';
const SECRET_PATHS = [
    ['telegram', 'botToken'],
    ['telegram', 'botPassword'],
    ['email', 'pass'],
    ['whatsapp', 'apiKey']
];

function maskAlertSecrets(cfg) {
    const copy = JSON.parse(JSON.stringify(cfg));
    for (const [section, key] of SECRET_PATHS) {
        if (copy[section] && copy[section][key]) copy[section][key] = SECRET_MASK;
    }
    return copy;
}

function restoreMaskedSecrets(merged) {
    const old = getAlertConfig();
    for (const [section, key] of SECRET_PATHS) {
        if (merged[section] && merged[section][key] === SECRET_MASK && old[section]) {
            merged[section][key] = old[section][key] || '';
        }
    }
    return merged;
}

function isWithinActiveSchedule(config) {
    if (!config.enabled) return false;
    if (!config.schedule || !config.schedule.enabled) return true;

    const parseMin = (hhmm, fallback) => {
        const parts = String(hhmm || fallback).split(':');
        const h = parseInt(parts[0], 10);
        const m = parseInt(parts[1], 10);
        if (isNaN(h) || isNaN(m)) return 0;
        return h * 60 + m;
    };

    const startMin = parseMin(config.schedule.startTime, '22:00');
    const endMin = parseMin(config.schedule.endTime, '06:00');
    const now = new Date();
    const nowMin = now.getHours() * 60 + now.getMinutes();

    if (startMin === endMin) return true;
    if (startMin < endMin) {
        return nowMin >= startMin && nowMin < endMin;
    }
    return nowMin >= startMin || nowMin < endMin;
}

app.get('/api/alert-config', (req, res) => {
    const cfg = getAlertConfig();
    res.json({
        ...maskAlertSecrets(cfg),
        isCurrentlyAlerting: isWithinActiveSchedule(cfg)
    });
});

app.post('/api/alert-config', (req, res) => {
    const merged = restoreMaskedSecrets({
        ...getAlertConfig(),
        ...req.body
    });
    saveAlertConfig(merged);
    restartTelegramBotPoller();
    res.json({
        message: 'Pengaturan peringatan berhasil disimpan!',
        isCurrentlyAlerting: isWithinActiveSchedule(merged)
    });
});

// Endpoint Tes Pengiriman Email SMTP
app.post('/api/test-email', async (req, res) => {
    const saved = getAlertConfig().email || {};
    const host = (req.body.host || saved.host || 'smtp.gmail.com').trim();
    const port = Number(req.body.port || saved.port || 587);
    const user = (req.body.user || saved.user || '').trim();
    const pass = (req.body.pass && req.body.pass !== SECRET_MASK) ? req.body.pass : saved.pass;
    const to = (req.body.to || saved.to || '').trim();

    if (!host || !user || !pass || !to) {
        return res.status(400).json({
            error: 'Lengkapi SMTP Host, Email Pengirim, App Password, dan Email Tujuan terlebih dahulu.'
        });
    }

    try {
        const transporter = nodemailer.createTransport({
            host,
            port,
            secure: port === 465,
            auth: { user, pass }
        });

        await transporter.verify();
        await transporter.sendMail({
            from: `"AI CCTV Security" <${user}>`,
            to,
            subject: `[TES SMTP BERHASIL] AI CCTV Security - ${new Date().toLocaleString('id-ID')}`,
            text: `Halo,\n\nKonfigurasi Email SMTP Anda pada AI CCTV Security System berjalan dengan baik.\nHost: ${host}:${port}\nPengirim: ${user}\nWaktu Tes: ${new Date().toLocaleString('id-ID')}`
        });

        res.json({
            message: `Email tes berhasil dikirim ke ${to}! Konfigurasi SMTP valid.`
        });
    } catch (err) {
        res.status(500).json({
            error: `Gagal kirim email SMTP: ${err.message}`
        });
    }
});

// ==========================================
// 5. BOT TELEGRAM DUA ARAH (LONG POLLING + WHITELIST & PASSWORD)
// ==========================================
let telegramPollTimer = null;
let telegramLastUpdateId = 0;
let pendingTelegramSnapshotChatId = null;
let pendingTelegramSnapshotRequestedAt = 0;
let telegramSnapshotChatId = null;
let telegramSnapshotClaimed = false;
const authenticatedTelegramChats = new Set();

async function sendTelegramText(botToken, chatId, text) {
    if (!botToken || !chatId) return;
    await axios.post(`https://api.telegram.org/bot${botToken}/sendMessage`, {
        chat_id: chatId,
        text,
        parse_mode: 'Markdown'
    });
}

async function sendTelegramMediaFile(botToken, chatId, filePath, caption, isVideo = false) {
    if (!botToken || !chatId || !fs.existsSync(filePath)) return;
    const endpoint = isVideo ? 'sendVideo' : 'sendPhoto';
    const fieldName = isVideo ? 'video' : 'photo';
    const mimeType = isVideo ? 'video/webm' : 'image/jpeg';

    const fileBuffer = fs.readFileSync(filePath);
    const blob = new Blob([fileBuffer], { type: mimeType });
    const form = new FormData();
    form.append('chat_id', String(chatId));
    form.append('caption', caption);
    form.append('parse_mode', 'Markdown');
    form.append(fieldName, blob, path.basename(filePath));

    const resp = await fetch(`https://api.telegram.org/bot${botToken}/${endpoint}`, {
        method: 'POST',
        body: form
    });
    if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`Telegram ${endpoint} gagal: ${errText}`);
    }
}

async function pollTelegramUpdates() {
    const cfg = getAlertConfig();
    if (!cfg.telegram || !cfg.telegram.enabled || !cfg.telegram.botToken) {
        return;
    }
    const token = cfg.telegram.botToken.trim();

    try {
        const res = await axios.get(`https://api.telegram.org/bot${token}/getUpdates`, {
            params: {
                offset: telegramLastUpdateId + 1,
                timeout: 15
            },
            timeout: 22000
        });

        const updates = (res.data && res.data.result) || [];
        for (const upd of updates) {
            telegramLastUpdateId = Math.max(telegramLastUpdateId, upd.update_id);
            const msg = upd.message;
            if (!msg || !msg.text) continue;

            const incomingChatId = String(msg.chat.id);
            const fullText = msg.text.trim();
            const parts = fullText.split(/\s+/);
            const cmd = parts[0].split('@')[0].toLowerCase();
            const argText = parts.slice(1).join(' ').trim();

            const configuredChatIdRaw = String(cfg.telegram.chatId || '').trim();
            const allowedChatIds = configuredChatIdRaw
                ? configuredChatIdRaw.split(',').map(id => id.trim()).filter(Boolean)
                : [];
            const botPassword = String(cfg.telegram.botPassword || '').trim();

            if (allowedChatIds.length > 0 && !allowedChatIds.includes(incomingChatId)) {
                continue;
            }

            if (allowedChatIds.length === 0 && !botPassword) {
                await sendTelegramText(
                    token,
                    incomingChatId,
                    `🤖 *AI CCTV Bot Terhubung!*\nChat ID Anda adalah: \`${incomingChatId}\`\nSilakan masukkan angka tersebut ke kolom *Chat ID* (dan atur *Password Bot*) di dashboard web lalu simpan.`
                );
                continue;
            }

            if (botPassword) {
                if (cmd === '/login') {
                    if (argText === botPassword) {
                        authenticatedTelegramChats.add(incomingChatId);
                        const setupHint = allowedChatIds.length === 0
                            ? `\n\nℹ️ Chat ID Anda: \`${incomingChatId}\` (simpan ke dashboard untuk kunci ganda).`
                            : '';
                        await sendTelegramText(
                            token,
                            incomingChatId,
                            `🔓 *Login Berhasil! Akses Bot Dibuka.*\n\n` +
                            `🛡️ *Perintah AI CCTV Security:*\n` +
                            `• \`/cek\` — Ambil foto kamera saat ini\n` +
                            `• \`/siaga\` — Aktifkan peringatan penuh sekarang\n` +
                            `• \`/nonaktif\` — Ubah ke mode diam (hanya catat log)\n` +
                            `• \`/status\` — Cek status sistem & jumlah log\n` +
                            `• \`/logout\` — Kunci kembali akses bot${setupHint}`
                        );
                    } else {
                        await sendTelegramText(token, incomingChatId, '❌ *Password salah.* Akses ditolak.');
                    }
                    continue;
                }

                if (cmd === '/logout') {
                    authenticatedTelegramChats.delete(incomingChatId);
                    await sendTelegramText(token, incomingChatId, '🔒 *Sesi bot dikunci kembali.* Ketik `/login <password>` untuk membuka akses.');
                    continue;
                }

                if (!authenticatedTelegramChats.has(incomingChatId)) {
                    await sendTelegramText(
                        token,
                        incomingChatId,
                        `🔒 *Bot AI CCTV Terkunci*\nKetik \`/login <password>\` untuk membuka akses perintah.`
                    );
                    continue;
                }
            }

            if (cmd === '/start' || cmd === '/help') {
                const logoutLine = botPassword ? `\n• \`/logout\` — Kunci kembali akses bot` : '';
                await sendTelegramText(
                    token,
                    incomingChatId,
                    `🛡️ *Perintah AI CCTV Security:*\n` +
                    `• \`/cek\` — Ambil foto kamera saat ini\n` +
                    `• \`/siaga\` — Aktifkan peringatan penuh sekarang\n` +
                    `• \`/nonaktif\` — Ubah ke mode diam (hanya catat log)\n` +
                    `• \`/status\` — Cek status sistem & jumlah log${logoutLine}`
                );
            } else if (cmd === '/siaga') {
                cfg.enabled = true;
                if (cfg.schedule) cfg.schedule.enabled = false;
                saveAlertConfig(cfg);
                await sendTelegramText(token, incomingChatId, '🚨 *Mode SIAGA PENUH Aktif!* Semua notifikasi & alarm aktif 24 jam.');
            } else if (cmd === '/nonaktif') {
                cfg.enabled = false;
                saveAlertConfig(cfg);
                await sendTelegramText(token, incomingChatId, '🔕 *Mode DIAM (Silent) Aktif.* Deteksi tetap tercatat di log web tanpa mengirim alarm.');
            } else if (cmd === '/status') {
                let totalEvents = 0;
                if (fs.existsSync(EVENTS_LOG_FILE)) {
                    try { totalEvents = JSON.parse(fs.readFileSync(EVENTS_LOG_FILE, 'utf8')).length; } catch (e) {}
                }
                const statusMode = isWithinActiveSchedule(cfg) ? '🚨 SIAGA AKTIF' : '🔕 MODE DIAM';
                await sendTelegramText(
                    token,
                    incomingChatId,
                    `📊 *Status AI CCTV Security*\n` +
                    `• Status Peringatan: *${statusMode}*\n` +
                    `• Stream RTSP Server: *${activeStreamInfo.active ? 'Aktif' : 'Standby'}*\n` +
                    `• Total Kejadian Tersimpan: *${totalEvents} log*`
                );
            } else if (cmd === '/cek') {
                pendingTelegramSnapshotChatId = incomingChatId;
                pendingTelegramSnapshotRequestedAt = Date.now();
                telegramSnapshotChatId = incomingChatId;
                telegramSnapshotClaimed = false;
                await sendTelegramText(token, incomingChatId, '📸 Mengambil tampilan kamera terbaru...');
            }
        }
    } catch (err) {
        // Abaikan timeout jaringan sesaat agar polling terus berjalan
    } finally {
        const latestCfg = getAlertConfig();
        if (latestCfg.telegram && latestCfg.telegram.enabled && latestCfg.telegram.botToken) {
            telegramPollTimer = setTimeout(pollTelegramUpdates, 800);
        } else {
            telegramPollTimer = null;
        }
    }
}

function restartTelegramBotPoller() {
    if (telegramPollTimer) {
        clearTimeout(telegramPollTimer);
        telegramPollTimer = null;
    }
    authenticatedTelegramChats.clear();
    const cfg = getAlertConfig();
    if (cfg.telegram && cfg.telegram.enabled && cfg.telegram.botToken) {
        pollTelegramUpdates();
    }
}

app.get('/api/telegram/poll-command', (req, res) => {
    if (
        pendingTelegramSnapshotChatId &&
        !telegramSnapshotClaimed &&
        (Date.now() - pendingTelegramSnapshotRequestedAt < 25000)
    ) {
        telegramSnapshotClaimed = true;
        pendingTelegramSnapshotChatId = null;
        return res.json({ takeSnapshot: true, chatId: telegramSnapshotChatId });
    }
    pendingTelegramSnapshotChatId = null;
    telegramSnapshotClaimed = false;
    res.json({ takeSnapshot: false });
});

app.post('/api/telegram/snapshot', async (req, res) => {
    const { screenshotBase64, sourceLabel, errorMsg } = req.body || {};
    const chatId = telegramSnapshotChatId;
    telegramSnapshotChatId = null;
    pendingTelegramSnapshotChatId = null;
    telegramSnapshotClaimed = false;

    const cfg = getAlertConfig();
    if (!chatId || !cfg.telegram || !cfg.telegram.botToken) {
        return res.json({ ok: false });
    }

    try {
        if (errorMsg || !screenshotBase64) {
            await sendTelegramText(cfg.telegram.botToken, chatId, `⚠️ ${errorMsg || 'Kamera sedang tidak memutar video di browser.'}`);
            return res.json({ ok: true });
        }

        const tmpSnap = path.join(EVENTS_DIR, `tg_check_${Date.now()}.jpg`);
        const b64 = screenshotBase64.replace(/^data:image\/\w+;base64,/, '');
        fs.writeFileSync(tmpSnap, Buffer.from(b64, 'base64'));

        await sendTelegramMediaFile(
            cfg.telegram.botToken,
            chatId,
            tmpSnap,
            `📸 *Snapshot Live (${sourceLabel || 'Kamera'})*\nWaktu: ${new Date().toLocaleString('id-ID')}`,
            false
        );
        try { fs.unlinkSync(tmpSnap); } catch (e) {}
        res.json({ ok: true });
    } catch (err) {
        console.error('Gagal mengirim snapshot Telegram:', err.message);
        res.status(500).json({ error: err.message });
    }
});

// ==========================================
// 6. DISPATCH NOTIFIKASI (TELEGRAM / EMAIL / WA)
// ==========================================
const lastAlertSentMap = {};

async function dispatchNotifications(eventRecord, screenshotFilePath) {
    const config = getAlertConfig();
    if (!isWithinActiveSchedule(config)) return;
    if (!config.triggers[eventRecord.category]) return;

    const now = Date.now();
    const cooldownMs = (Number(config.cooldownSeconds) || 30) * 1000;
    const key = `${eventRecord.category}_${eventRecord.label}`;
    if (lastAlertSentMap[key] && (now - lastAlertSentMap[key] < cooldownMs)) {
        return;
    }
    lastAlertSentMap[key] = now;

    const messageText = `🚨 *PERINGATAN KEAMANAN AI*\n` +
        `• Kejadian: *${eventRecord.label}*\n` +
        `• Kategori: ${eventRecord.category.toUpperCase()}\n` +
        `• Sumber: ${eventRecord.sourceLabel}\n` +
        `• Waktu: ${eventRecord.timestamp}\n` +
        `• Akurasi: ${eventRecord.confidence}`;

    if (config.telegram && config.telegram.enabled && config.telegram.botToken && config.telegram.chatId) {
        const targetChatIds = String(config.telegram.chatId).split(',').map(id => id.trim()).filter(Boolean);
        for (const targetId of targetChatIds) {
            try {
                await sendTelegramMediaFile(
                    config.telegram.botToken.trim(),
                    targetId,
                    screenshotFilePath,
                    messageText,
                    false
                );
                console.log('Notifikasi foto Telegram terkirim ke:', targetId);
            } catch (err) {
                console.error('Gagal mengirim foto Telegram:', err.message);
            }
        }
    }

    if (config.email.enabled && config.email.user && config.email.to) {
        try {
            const transporter = nodemailer.createTransport({
                host: config.email.host,
                port: Number(config.email.port) || 587,
                secure: Number(config.email.port) === 465,
                auth: { user: config.email.user, pass: config.email.pass }
            });

            await transporter.sendMail({
                from: `"AI CCTV Security" <${config.email.user}>`,
                to: config.email.to,
                subject: `[CCTV ALERT] ${eventRecord.label} - ${eventRecord.timestamp}`,
                text: messageText.replace(/\*/g, ''),
                attachments: [{ filename: path.basename(screenshotFilePath), path: screenshotFilePath }]
            });
            console.log('Email peringatan terkirim ke:', config.email.to);
        } catch (err) {
            console.error('Gagal mengirim email:', err.message);
        }
    }

    if (config.whatsapp.enabled && config.whatsapp.phone) {
        try {
            if (config.whatsapp.provider === 'fonnte') {
                await axios.post(
                    config.whatsapp.apiUrl || 'https://api.fonnte.com/send',
                    { target: config.whatsapp.phone, message: messageText },
                    { headers: { Authorization: config.whatsapp.apiKey } }
                );
            } else if (config.whatsapp.provider === 'callmebot') {
                const encodedMsg = encodeURIComponent(messageText);
                const url = `https://api.callmebot.com/whatsapp.php?phone=${config.whatsapp.phone}&text=${encodedMsg}&apikey=${config.whatsapp.apiKey}`;
                await axios.get(url);
            } else {
                await axios.post(config.whatsapp.apiUrl, {
                    chat_id: config.whatsapp.phone,
                    text: messageText,
                    event: eventRecord
                });
            }
            console.log('Notifikasi WhatsApp/Webhook terkirim.');
        } catch (err) {
            console.error('Gagal mengirim WhatsApp:', err.message);
        }
    }
}

// ==========================================
// 7. AUTO-SAVE EVENT, KLIP VIDEO & PEMBERSIHAN OTOMATIS
// ==========================================
app.post('/api/events', async (req, res) => {
    const { category, label, confidence, sourceLabel, videoTime, screenshotBase64 } = req.body;
    if (!label || !screenshotBase64) {
        return res.status(400).json({ error: 'Data event atau screenshot kosong.' });
    }

    const eventId = Date.now();
    const fileName = `evt_${eventId}_${category}.jpg`;
    const filePath = path.join(EVENTS_DIR, fileName);
    const base64Data = screenshotBase64.replace(/^data:image\/\w+;base64,/, '');
    fs.writeFileSync(filePath, Buffer.from(base64Data, 'base64'));

    const newEvent = {
        id: eventId,
        category,
        label,
        confidence: confidence || '-',
        sourceLabel: sourceLabel || 'Kamera',
        videoTime: videoTime || '-',
        timestamp: new Date().toLocaleString('id-ID'),
        screenshotUrl: `/events/${fileName}`,
        clipUrl: ''
    };

    let logs = [];
    if (fs.existsSync(EVENTS_LOG_FILE)) {
        try { logs = JSON.parse(fs.readFileSync(EVENTS_LOG_FILE, 'utf8')); } catch (e) {}
    }

    logs.unshift(newEvent);
    if (logs.length > 400) logs = logs.slice(0, 400);
    fs.writeFileSync(EVENTS_LOG_FILE, JSON.stringify(logs, null, 2));

    dispatchNotifications(newEvent, filePath);

    res.json({ message: 'Event & screenshot tersimpan.', event: newEvent });
});

app.post('/api/events/:id/clip', async (req, res) => {
    const eventId = Number(req.params.id);
    const { videoBase64 } = req.body || {};
    if (!videoBase64) {
        return res.status(400).json({ error: 'Data klip video kosong.' });
    }

    let targetEvent = null;
    let logs = [];
    if (fs.existsSync(EVENTS_LOG_FILE)) {
        try {
            logs = JSON.parse(fs.readFileSync(EVENTS_LOG_FILE, 'utf8'));
            const idx = logs.findIndex(item => item.id === eventId);
            if (idx >= 0) targetEvent = logs[idx];
        } catch (e) {}
    }
    if (!targetEvent) {
        return res.status(404).json({ error: 'Event tidak ditemukan.' });
    }

    const clipFileName = `clip_${eventId}.webm`;
    const clipFilePath = path.join(EVENTS_DIR, clipFileName);
    const rawBase64 = videoBase64.replace(/^data:video\/[\w+;=-]+;base64,/, '');
    fs.writeFileSync(clipFilePath, Buffer.from(rawBase64, 'base64'));

    const idx = logs.findIndex(item => item.id === eventId);
    if (idx >= 0) {
        logs[idx].clipUrl = `/events/${clipFileName}`;
        fs.writeFileSync(EVENTS_LOG_FILE, JSON.stringify(logs, null, 2));
    }

    const cfg = getAlertConfig();
    if (
        targetEvent &&
        isWithinActiveSchedule(cfg) &&
        cfg.triggers[targetEvent.category] &&
        cfg.telegram && cfg.telegram.enabled && cfg.telegram.botToken && cfg.telegram.chatId
    ) {
        const targetChatIds = String(cfg.telegram.chatId).split(',').map(id => id.trim()).filter(Boolean);
        for (const targetId of targetChatIds) {
            sendTelegramMediaFile(
                cfg.telegram.botToken.trim(),
                targetId,
                clipFilePath,
                `🎬 *Rekaman Klip Kejadian:* ${targetEvent.label} (${targetEvent.timestamp})`,
                true
            ).catch(err => console.error('Gagal mengirim klip ke Telegram:', err.message));
        }
    }

    res.json({ message: 'Klip video kejadian tersimpan.', clipUrl: `/events/${clipFileName}` });
});

app.get('/api/events', (req, res) => {
    if (!fs.existsSync(EVENTS_LOG_FILE)) return res.json([]);
    try {
        res.json(JSON.parse(fs.readFileSync(EVENTS_LOG_FILE, 'utf8')));
    } catch (e) {
        res.json([]);
    }
});

app.delete('/api/events', (req, res) => {
    fs.writeFileSync(EVENTS_LOG_FILE, '[]');
    if (fs.existsSync(EVENTS_DIR)) {
        fs.readdirSync(EVENTS_DIR).forEach(f => {
            if (!f.startsWith('scan_')) {
                try { fs.unlinkSync(path.join(EVENTS_DIR, f)); } catch (e) {}
            }
        });
    }
    res.json({ message: 'Semua log, screenshot & klip kejadian telah dihapus.' });
});

function runStorageCleanup(retentionDays) {
    const days = Number(retentionDays);
    if (!days || days <= 0) return 0;

    const cutoffMs = Date.now() - (days * 24 * 60 * 60 * 1000);
    let deletedCount = 0;

    [EVENTS_DIR, UPLOADS_DIR].forEach(dir => {
        if (!fs.existsSync(dir)) return;
        fs.readdirSync(dir).forEach(file => {
            if (dir === EVENTS_DIR && file.startsWith('scan_')) return;
            const fullPath = path.join(dir, file);
            try {
                const stat = fs.statSync(fullPath);
                if (stat.isFile() && stat.mtimeMs < cutoffMs) {
                    fs.unlinkSync(fullPath);
                    deletedCount++;
                }
            } catch (e) {}
        });
    });

    if (fs.existsSync(EVENTS_LOG_FILE)) {
        try {
            const logs = JSON.parse(fs.readFileSync(EVENTS_LOG_FILE, 'utf8'));
            const filtered = logs.filter(ev => {
                const imgPath = path.join(PUBLIC_DIR, ev.screenshotUrl || '');
                return fs.existsSync(imgPath);
            });
            if (filtered.length !== logs.length) {
                fs.writeFileSync(EVENTS_LOG_FILE, JSON.stringify(filtered, null, 2));
            }
        } catch (e) {}
    }

    if (deletedCount > 0) {
        console.log(`Auto-Cleanup: ${deletedCount} file lama (> ${days} hari) dihapus.`);
    }
    return deletedCount;
}

app.post('/api/cleanup', (req, res) => {
    const cfg = getAlertConfig();
    const deleted = runStorageCleanup(cfg.retentionDays || 7);
    res.json({ message: `Pembersihan selesai: ${deleted} file lama dihapus.` });
});

// ==========================================
// 8. SIMPAN, BACA & HAPUS HASIL SCAN VIDEO (MENIT:DETIK + SCREENSHOT)
// ==========================================
app.post('/api/save-search', (req, res) => {
    const { targetName, targetCategory, sourceLabel, timestamps } = req.body;
    if (!targetName || !timestamps) {
        return res.status(400).json({ error: 'Data hasil pencarian tidak lengkap.' });
    }

    let records = [];
    if (fs.existsSync(SAVED_SEARCH_FILE)) {
        try { records = JSON.parse(fs.readFileSync(SAVED_SEARCH_FILE, 'utf8')); } catch (e) {}
    }

    const recordId = Date.now();
    const savedTimestamps = timestamps.map((t, idx) => {
        let thumbUrl = t.thumbnailUrl || '';
        if (t.thumbnail && t.thumbnail.startsWith('data:image/')) {
            const snapFile = `scan_${recordId}_${idx}.jpg`;
            const snapPath = path.join(EVENTS_DIR, snapFile);
            const b64 = t.thumbnail.replace(/^data:image\/\w+;base64,/, '');
            try {
                fs.writeFileSync(snapPath, Buffer.from(b64, 'base64'));
                thumbUrl = `/events/${snapFile}`;
            } catch (e) {}
        }
        return {
            seconds: t.seconds,
            formatted: t.formatted,
            confidence: t.confidence || '',
            thumbnailUrl: thumbUrl
        };
    });

    const newRecord = {
        id: recordId,
        targetName,
        targetCategory: targetCategory || 'people',
        sourceLabel: sourceLabel || 'Video',
        timestamps: savedTimestamps,
        savedAt: new Date().toLocaleString('id-ID')
    };

    records.unshift(newRecord);
    fs.writeFileSync(SAVED_SEARCH_FILE, JSON.stringify(records, null, 2));

    res.json({ message: 'Hasil scan waktu & screenshot berhasil disimpan!', record: newRecord });
});

app.get('/api/saved-searches', (req, res) => {
    if (!fs.existsSync(SAVED_SEARCH_FILE)) return res.json([]);
    try {
        res.json(JSON.parse(fs.readFileSync(SAVED_SEARCH_FILE, 'utf8')));
    } catch (e) {
        res.json([]);
    }
});

app.delete('/api/saved-searches/:id', (req, res) => {
    const targetId = Number(req.params.id);
    if (!fs.existsSync(SAVED_SEARCH_FILE)) {
        return res.json({ message: 'Riwayat kosong.' });
    }

    try {
        const records = JSON.parse(fs.readFileSync(SAVED_SEARCH_FILE, 'utf8'));
        const toDelete = records.find(r => r.id === targetId);
        if (toDelete && Array.isArray(toDelete.timestamps)) {
            toDelete.timestamps.forEach(t => {
                if (t.thumbnailUrl && t.thumbnailUrl.startsWith('/events/scan_')) {
                    const imgPath = path.join(PUBLIC_DIR, t.thumbnailUrl);
                    if (fs.existsSync(imgPath)) {
                        try { fs.unlinkSync(imgPath); } catch (e) {}
                    }
                }
            });
        }
        const remaining = records.filter(r => r.id !== targetId);
        fs.writeFileSync(SAVED_SEARCH_FILE, JSON.stringify(remaining, null, 2));
        res.json({ message: 'Riwayat scan berhasil dihapus.' });
    } catch (e) {
        res.status(500).json({ error: 'Gagal menghapus riwayat scan.' });
    }
});

// ===== Update Sistem / Dependensi AI (npm) =====
const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';
let updateJob = { running: false, phase: 'idle', log: [], startedAt: null };

// ===== Restart otomatis setelah update berhasil =====
// Phase job disimpan ke file agar status tetap terbaca benar setelah server restart
// (state in-memory hilang saat proses baru jalan).
const JOB_STATE_FILE = path.join(BASE_DIR, 'job_state.json');

function persistJobState(type, phase) {
    try {
        fs.writeFileSync(JOB_STATE_FILE, JSON.stringify({ type, phase, ts: Date.now() }));
    } catch (e) {}
}

function readJobState(type) {
    try {
        if (!fs.existsSync(JOB_STATE_FILE)) return null;
        const st = JSON.parse(fs.readFileSync(JOB_STATE_FILE, 'utf8'));
        // Anggap valid hanya bila fresh (<10 menit) dan type cocok
        if (st && st.type === type && Date.now() - st.ts < 10 * 60 * 1000) return st.phase;
    } catch (e) {}
    return null;
}

function scheduleAutoRestart(reason) {
    try {
        pushUpdateLog(`🔄 Server akan restart otomatis dalam beberapa detik (${reason})...`);
        const child = spawn(process.execPath, [path.join(BASE_DIR, 'auto-restart.js')], {
            cwd: BASE_DIR, detached: true, stdio: 'ignore', windowsHide: true
        });
        child.unref();
    } catch (e) {}
}

function pushUpdateLog(line) {
    const clean = String(line).replace(/\x1b\[[0-9;]*m/g, '').trimEnd();
    if (clean) {
        updateJob.log.push(clean.slice(0, 500));
        if (updateJob.log.length > 400) updateJob.log.shift();
    }
}

function semverMajor(v) {
    const m = String(v || '').match(/(\d+)/);
    return m ? parseInt(m[1], 10) : 0;
}

function computeUpdateWarnings(packages) {
    const warnings = [];
    (packages || []).forEach(p => {
        const cur = semverMajor(p.current);
        const wanted = semverMajor(p.wanted || p.current);
        // Hanya peringatkan bila "npm update" benar-benar akan memasang lompatan major
        // (wanted = target yang diinstall npm update sesuai range semver di package.json).
        // Versi "latest" di luar range TIDAK diinstall npm update, jadi cukup info.
        if (wanted > cur) {
            warnings.push(`${p.name}: ${p.current} → ${p.wanted} (npm update akan memasang major version baru — berisiko merusak kompatibilitas)`);
        }
    });
    return warnings;
}

// Petunjuk file/fitur aplikasi yang memakai tiap paket — untuk melaporkan
// "file apa saja yang terdampak" saat ada celah keamanan.
const AUDIT_USAGE_HINTS = {
    'nodemailer': 'server.js — pengiriman email notifikasi/peringatan',
    'axios': 'server.js — request HTTP ke Telegram, WhatsApp & YouTube',
    'express': 'server.js — web server & REST API',
    'multer': 'server.js — upload file dataset',
    'socket.io': 'server.js & public/app.js — komunikasi realtime',
    'hls.js': 'public/app.js — pemutaran stream HLS di browser',
    'cors': 'server.js — CORS middleware',
    'dotenv': 'server.js — load file .env',
    'node-fetch': 'dependency internal face-api.js (hanya berjalan di browser, tidak terekspos ke server)',
    'face-api.js': 'public/face-engine.html — deteksi wajah di browser',
    'tfjs': 'dependency face-api.js — inferensi TensorFlow di browser',
    '@tensorflow': 'dependency face-api.js — inferensi TensorFlow di browser'
};

function auditUsageHint(name) {
    if (AUDIT_USAGE_HINTS[name]) return AUDIT_USAGE_HINTS[name];
    const key = Object.keys(AUDIT_USAGE_HINTS).find(k => name.includes(k));
    return key ? AUDIT_USAGE_HINTS[key] : null;
}

// Ringkasan `npm audit` — untuk mendeteksi celah keamanan yang benar-benar terpasang.
function getNpmAudit() {
    return new Promise((resolve) => {
        const child = spawn(npmCmd, ['audit', '--omit=dev', '--json'], { cwd: BASE_DIR, shell: true });
        let out = '';
        child.stdout.on('data', d => { out += d; });
        child.stderr.on('data', d => { out += d; });
        const timer = setTimeout(() => {
            try { child.kill(); } catch (e) {}
            resolve(null);
        }, 90000);
        child.on('close', () => {
            clearTimeout(timer);
            try {
                const data = JSON.parse(out || '{}');
                const meta = (data.metadata && data.metadata.vulnerabilities) || {};
                const vulns = data.vulnerabilities || {};
                // Detail per paket: severity, range versi rentan, fix yang tersedia
                // (termasuk apakah fix-nya major/breaking) & paket yang ikut terdampak.
                const details = Object.entries(vulns)
                    .filter(([, v]) => v && v.severity !== 'info')
                    .sort((a, b) => ({ critical: 0, high: 1, moderate: 2, low: 3 }[a[1].severity] ?? 9) - ({ critical: 0, high: 1, moderate: 2, low: 3 }[b[1].severity] ?? 9))
                    .map(([name, v]) => {
                        const fix = v.fixAvailable;
                        let fixInfo = null;
                        if (fix) {
                            if (typeof fix === 'object') {
                                fixInfo = {
                                    version: fix.version || null,
                                    isMajor: !!fix.isSemVerMajor,
                                    name: fix.name || name
                                };
                            } else {
                                fixInfo = { version: String(fix), isMajor: null, name };
                            }
                        }
                        const viaTitles = (v.via || [])
                            .filter(x => x && typeof x === 'object')
                            .map(x => x.title || x.name || x.source)
                            .filter(Boolean)
                            .slice(0, 3);
                        return {
                            name,
                            severity: v.severity,
                            range: v.range || null,
                            fixAvailable: !!fix,
                            fixInfo,
                            effects: (v.effects || []).slice(0, 8),
                            via: viaTitles,
                            usage: auditUsageHint(name)
                        };
                    });
                const highOrCritical = details
                    .filter(d => d.severity === 'high' || d.severity === 'critical')
                    .map(d => `${d.name} (${d.severity})`);
                resolve({
                    total: meta.total || 0,
                    critical: meta.critical || 0,
                    high: meta.high || 0,
                    moderate: meta.moderate || 0,
                    low: meta.low || 0,
                    highOrCritical: highOrCritical.slice(0, 8),
                    details: details.filter(d => d.severity === 'high' || d.severity === 'critical' || d.severity === 'moderate').slice(0, 20)
                });
            } catch (e) {
                resolve(null);
            }
        });
        child.on('error', () => { clearTimeout(timer); resolve(null); });
    });
}

function getNpmOutdated() {
    return new Promise((resolve, reject) => {
        const child = spawn(npmCmd, ['outdated', '--json'], { cwd: BASE_DIR, shell: true });
        let out = '';
        child.stdout.on('data', d => { out += d; });
        child.stderr.on('data', d => { out += d; });
        const timer = setTimeout(() => {
            try { child.kill(); } catch (e) {}
            reject(new Error('Timeout saat memeriksa update (120s).'));
        }, 120000);
        child.on('close', () => {
            clearTimeout(timer);
            try {
                const data = JSON.parse(out || '{}');
                resolve(Object.entries(data).map(([name, v]) => ({
                    name,
                    current: v.current, wanted: v.wanted, latest: v.latest
                })));
            } catch (e) {
                // npm outdated exit 1 saat ada update & output bisa non-JSON di stderr
                resolve([]);
            }
        });
        child.on('error', (e) => {
            clearTimeout(timer);
            reject(e);
        });
    });
}

const UPDATE_BACKUP_DIR = path.join(BASE_DIR, 'backups');

function backupPackageFiles() {
    const ts = Date.now();
    const dir = path.join(UPDATE_BACKUP_DIR, `update-${ts}`);
    fs.mkdirSync(dir, { recursive: true });
    ['package.json', 'package-lock.json'].forEach(f => {
        const src = path.join(BASE_DIR, f);
        if (fs.existsSync(src)) fs.copyFileSync(src, path.join(dir, f));
    });
    return dir;
}

function restorePackageFiles(dir) {
    ['package.json', 'package-lock.json'].forEach(f => {
        const src = path.join(dir, f);
        const dest = path.join(BASE_DIR, f);
        if (fs.existsSync(src)) fs.copyFileSync(src, dest);
    });
}

function runNpmCommand(args, timeoutMs = 600000) {
    return new Promise((resolve) => {
        const child = spawn(npmCmd, args, { cwd: BASE_DIR, shell: true });
        let out = '';
        const onData = d => {
            const s = d.toString();
            out += s;
            s.split(/\r?\n/).forEach(pushUpdateLog);
        };
        child.stdout.on('data', onData);
        child.stderr.on('data', onData);
        const timer = setTimeout(() => {
            try { child.kill(); } catch (e) {}
            resolve({ code: -1, output: out + '\n[timeout]' });
        }, timeoutMs);
        child.on('error', e => {
            clearTimeout(timer);
            resolve({ code: -1, output: out + '\n' + e.message });
        });
        child.on('close', code => {
            clearTimeout(timer);
            resolve({ code, output: out });
        });
    });
}

function validateAfterUpdate() {
    return new Promise((resolve) => {
        const serverFile = path.join(BASE_DIR, 'server.js');
        if (!fs.existsSync(serverFile)) {
            return resolve({ ok: true });
        }
        const check = spawn(process.execPath, ['--check', 'server.js'], { cwd: BASE_DIR });
        let err = '';
        check.stderr.on('data', d => { err += d; });
        check.on('close', code => {
            if (code !== 0) {
                return resolve({ ok: false, error: 'Syntax error server.js: ' + err.slice(0, 300) });
            }
            const deps = Object.keys((require('./package.json').dependencies) || {});
            const script = deps.map(d =>
                `try{require.resolve(${JSON.stringify(d)},{paths:[process.cwd()]})}catch(e){console.error('MISSING:'+${JSON.stringify(d)});process.exit(1)}`
            ).join(';') + ';console.log("deps-ok")';
            const v = spawn(process.execPath, ['-e', script], { cwd: BASE_DIR });
            let out = '';
            v.stdout.on('data', d => { out += d; });
            v.stderr.on('data', d => { out += d; });
            v.on('close', c => resolve(c === 0 ? { ok: true } : { ok: false, error: 'Dependency tidak lengkap: ' + out.slice(0, 300) }));
            v.on('error', e => resolve({ ok: false, error: e.message }));
        });
        check.on('error', e => resolve({ ok: false, error: e.message }));
    });
}

app.get('/api/system/info', (req, res) => {
    try {
        const pkg = require('./package.json');
        const mu = process.memoryUsage();
        res.json({
            version: pkg.version,
            node: process.version,
            platform: process.platform,
            ramMB: Math.round(mu.rss / 1048576)
        });
    } catch (e) {
        res.json({ version: '?', node: process.version, platform: process.platform });
    }
});

app.get('/api/system/update/check', async (req, res) => {
    try {
        const [packages, audit] = await Promise.all([getNpmOutdated(), getNpmAudit()]);
        const warnings = computeUpdateWarnings(packages);
        res.json({ packages, warnings, audit });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/api/system/update', (req, res) => {
    if (updateJob.running) {
        return res.status(409).json({ error: 'Update sedang berjalan, tunggu selesai.' });
    }
    updateJob = { running: true, phase: 'updating', log: [], startedAt: Date.now() };
    res.json({ started: true });

    (async () => {
        try {
            pushUpdateLog('Membuat backup package.json & package-lock.json...');
            const backupDir = backupPackageFiles();
            pushUpdateLog(`Backup tersimpan di: ${backupDir}`);

            try {
                const outdated = await getNpmOutdated();
                const warnings = computeUpdateWarnings(outdated);
                if (warnings.length) {
                    warnings.forEach(w => pushUpdateLog('⚠️ PERINGATAN: ' + w));
                    pushUpdateLog('⚠️ Update mayor dapat merusak kompatibilitas. Sistem akan otomatis rollback bila validasi gagal.');
                }
            } catch (e) {
                pushUpdateLog('Tidak dapat memeriksa versi terbaru: ' + e.message);
            }

            pushUpdateLog('Menjalankan npm update...');
            const upd = await runNpmCommand(['update'], 600000);
            if (upd.code !== 0) {
                updateJob.phase = 'error';
                pushUpdateLog(`✖ npm update gagal (exit code ${upd.code}). Mengembalikan versi sebelumnya...`);
                restorePackageFiles(backupDir);
                pushUpdateLog('Menjalankan npm install untuk rollback...');
                await runNpmCommand(['install'], 600000);
                pushUpdateLog('Rollback selesai. Periksa log di atas.');
                return;
            }

            pushUpdateLog('Memvalidasi hasil update (syntax & dependency)...');
            const valid = await validateAfterUpdate();
            if (!valid.ok) {
                updateJob.phase = 'error';
                pushUpdateLog('✖ Validasi gagal: ' + valid.error);
                pushUpdateLog('⚠️ Update berisiko merusak aplikasi. Mengembalikan versi sebelumnya (rollback)...');
                restorePackageFiles(backupDir);
                pushUpdateLog('Menjalankan npm install untuk rollback...');
                await runNpmCommand(['install'], 600000);
                pushUpdateLog('Rollback selesai. Aplikasi kembali ke versi stabil.');
                return;
            }

            updateJob.phase = 'done';
            persistJobState('update', 'done');
            pushUpdateLog('✔ npm update selesai & tervalidasi.');
            pushUpdateLog('🔄 Server restart otomatis untuk menerapkan update...');
            scheduleAutoRestart('npm update');
        } catch (e) {
            updateJob.phase = 'error';
            pushUpdateLog('✖ Update error: ' + e.message);
        } finally {
            updateJob.running = false;
            persistJobState('update', updateJob.phase);
        }
    })();
});

// Perbaiki celah keamanan dengan `npm audit fix` — HANYA fix non-breaking.
// Fix major/breaking (mis. nodemailer 6→11) tidak disentuh; user harus update manual.
// Sama seperti npm update: backup package files + validasi + rollback otomatis.
app.post('/api/system/audit/fix', (req, res) => {
    if (updateJob.running) {
        return res.status(409).json({ error: 'Update sedang berjalan, tunggu selesai.' });
    }
    updateJob = { running: true, phase: 'audit-fix', log: [], startedAt: Date.now() };
    res.json({ started: true });

    (async () => {
        try {
            pushUpdateLog('🛠️ Menjalankan npm audit fix (hanya fix non-breaking)...');
            pushUpdateLog('Membuat backup package.json & package-lock.json...');
            const backupDir = backupPackageFiles();
            pushUpdateLog(`Backup tersimpan di: ${backupDir}`);

            const fix = await runNpmCommand(['audit', 'fix'], 300000);
            if (fix.code !== 0) {
                updateJob.phase = 'error';
                pushUpdateLog(`✖ npm audit fix gagal (exit code ${fix.code}). Mengembalikan versi sebelumnya...`);
                restorePackageFiles(backupDir);
                await runNpmCommand(['install'], 600000);
                pushUpdateLog('Rollback selesai.');
                return;
            }

            pushUpdateLog('Memvalidasi hasil perbaikan (syntax & dependency)...');
            const valid = await validateAfterUpdate();
            if (!valid.ok) {
                updateJob.phase = 'error';
                pushUpdateLog('✖ Validasi gagal: ' + valid.error);
                pushUpdateLog('⚠️ Perbaikan berisiko merusak aplikasi. Rollback ke versi stabil...');
                restorePackageFiles(backupDir);
                await runNpmCommand(['install'], 600000);
                pushUpdateLog('Rollback selesai. Aplikasi kembali stabil.');
                return;
            }

            updateJob.phase = 'done';
            persistJobState('update', 'done');
            pushUpdateLog('✔ npm audit fix selesai & tervalidasi. Celah dengan fix non-breaking sudah ditambal.');
            pushUpdateLog('⚠️ Celah yang fix-nya major/breaking (mis. nodemailer) TIDAK diubah — update manual diperlukan.');
            pushUpdateLog('🔄 Server restart otomatis untuk menerapkan perbaikan...');
            scheduleAutoRestart('npm audit fix');
        } catch (e) {
            updateJob.phase = 'error';
            pushUpdateLog('✖ Audit fix error: ' + e.message);
        } finally {
            updateJob.running = false;
            persistJobState('update', updateJob.phase);
        }
    })();
});

app.get('/api/system/update/status', (req, res) => {
    res.json({
        running: updateJob.running,
        // Setelah restart, kembalikan phase terakhir yang tersimpan di file
        phase: updateJob.running ? updateJob.phase : (readJobState('update') || updateJob.phase),
        startedAt: updateJob.startedAt,
        log: updateJob.log.slice(-120)
    });
});

// Update binary yt-dlp itu sendiri (YouTube sering mengubah format yang merusak extractor lama)
app.post('/api/system/ytdlp/update', async (req, res) => {
    try {
        const bin = await ensureYtDlpBinary();
        const out = await new Promise((resolve, reject) => {
            const proc = spawn(bin, ['-U'], { cwd: BASE_DIR });
            let stdout = '', stderr = '';
            const timer = setTimeout(() => {
                try { proc.kill('SIGKILL'); } catch (e) {}
                reject(new Error('Timeout update yt-dlp (120 detik).'));
            }, 120000);
            proc.stdout.on('data', d => { stdout += d.toString(); });
            proc.stderr.on('data', d => { stderr += d.toString(); });
            proc.on('error', err => { clearTimeout(timer); reject(err); });
            proc.on('close', code => {
                clearTimeout(timer);
                resolve({ code, output: (stdout + '\n' + stderr).trim() });
            });
        });
        res.json({ success: out.code === 0, output: out.output || '(tidak ada output)' });
        if (out.code === 0) {
            scheduleAutoRestart('update yt-dlp');
        }
    } catch (e) {
        res.status(500).json({ success: false, output: e.message });
    }
});

// ===== Update Model AI (face-api, COCO-SSD, MobileNet weights) =====
let modelJob = { running: false, phase: 'idle', log: [], startedAt: null };

function pushModelLog(chunk) {
    String(chunk).split(/\r?\n/).forEach(line => {
        const clean = line.replace(/\x1b\[[0-9;]*m/g, '').trim();
        if (clean) {
            modelJob.log.push(clean.slice(0, 500));
            if (modelJob.log.length > 400) modelJob.log.shift();
        }
    });
}

app.get('/api/system/models/info', (req, res) => {
    try {
        const modelsDir = path.join(PUBLIC_DIR, 'models');
        let totalBytes = 0, fileCount = 0;
        const walk = (dir) => {
            if (!fs.existsSync(dir)) return;
            fs.readdirSync(dir, { withFileTypes: true }).forEach(e => {
                const p = path.join(dir, e.name);
                if (e.isDirectory()) walk(p);
                else { totalBytes += fs.statSync(p).size; fileCount++; }
            });
        };
        walk(modelsDir);
        res.json({
            dir: 'public/models',
            sizeMB: Math.round(totalBytes / 1048576 * 10) / 10,
            fileCount
        });
    } catch (e) {
        res.status(500).json({ error: e.message });
    }
});

app.post('/api/system/models/update', (req, res) => {
    if (modelJob.running) {
        return res.status(409).json({ error: 'Update model sedang berjalan, tunggu selesai.' });
    }
    modelJob = { running: true, phase: 'updating', log: [], startedAt: Date.now() };
    pushModelLog('Memulai update model AI incremental (hanya file yang berubah)...');
    res.json({ started: true });

    (async () => {
        // Tangkap stdout setup-models agar progres bisa dipoll client
        const origWrite = process.stdout.write.bind(process.stdout);
        process.stdout.write = (...args) => {
            try { pushModelLog(String(args[0])); } catch (e) {}
            return origWrite(...args);
        };
        try {
            const customSetup = require('./setup-models');
            if (typeof customSetup.updateModels !== 'function') {
                throw new Error('Fungsi updateModels tidak tersedia di setup-models.');
            }
            const result = await customSetup.updateModels();
            if (result && result.verified === false) {
                modelJob.phase = 'error';
                pushModelLog('✖ Update model selesai tetapi VERIFIKASI GAGAL — beberapa file model tidak valid. Periksa log di atas.');
            } else {
                modelJob.phase = 'done';
                persistJobState('models', 'done');
                pushModelLog(`✔ Update model selesai. ${result ? result.updated : 0} file diperbarui, ${result ? result.skipped : 0} sudah terbaru.`);
                pushModelLog('🔄 Server restart otomatis...');
                scheduleAutoRestart('update model AI');
            }
        } catch (e) {
            modelJob.phase = 'error';
            pushModelLog('✖ Gagal update model: ' + e.message);
        } finally {
            process.stdout.write = origWrite;
            modelJob.running = false;
            persistJobState('models', modelJob.phase);
        }
    })();
});

app.get('/api/system/models/status', (req, res) => {
    res.json({
        running: modelJob.running,
        phase: modelJob.running ? modelJob.phase : (readJobState('models') || modelJob.phase),
        startedAt: modelJob.startedAt,
        log: modelJob.log.slice(-150)
    });
});

// Error handler untuk kegagalan multer (batas ukuran, tipe file, nama tidak valid, dll.)
app.use((err, req, res, next) => {
    if (res.headersSent) return next(err);
    res.status(400).json({ error: err.message || 'Permintaan upload tidak valid.' });
});

const PID_FILE = path.join(BASE_DIR, 'server.pid');
const cleanupPidFile = () => { try { fs.unlinkSync(PID_FILE); } catch (e) {} };

process.on('SIGINT', () => {
    stopFfmpegStream();
    cleanupPidFile();
    process.exit();
});
process.on('SIGTERM', () => {
    stopFfmpegStream();
    cleanupPidFile();
    process.exit();
});

ensureModelsDownloaded()
    .then(() => {
        const cfg = getAlertConfig();
        runStorageCleanup(cfg.retentionDays);
        setInterval(() => runStorageCleanup(getAlertConfig().retentionDays), 6 * 60 * 60 * 1000);
        restartTelegramBotPoller();

        const server = app.listen(PORT);
        server.on('error', (err) => {
            if (err.code === 'EADDRINUSE') {
                console.error(`\n❌ Port ${PORT} sudah dipakai proses lain.`);
                console.error(`   Kemungkinan instance server lama masih berjalan.`);
                console.error(`   • Matikan instance lama, atau`);
                console.error(`   • Jalankan di port lain:  PORT=3001 npm start\n`);
            } else {
                console.error('Gagal menjalankan server:', err.message);
            }
            process.exit(1);
        });
        server.on('listening', () => {
            try {
                fs.writeFileSync(path.join(BASE_DIR, 'server.pid'), String(process.pid));
            } catch (e) {}
            console.log(`Server AI Security berjalan di http://localhost:${PORT}`);

            // Versi desktop (exe): otomatis buka browser default ke aplikasi.
            // Di Electron, jendela internal yang dipakai — jangan buka browser.
            if (IS_COMPILED && !process.versions.electron) {
                const url = `http://localhost:${PORT}`;
                const cmd = process.platform === 'win32'
                    ? `start "" "${url}"`
                    : process.platform === 'darwin' ? `open "${url}"` : `xdg-open "${url}"`;
                exec(cmd, { windowsHide: true }, () => {});
            }
        });
    })
    .catch((err) => {
        console.error('Gagal menyiapkan model AI saat startup:', err.message);
    });