const video = document.getElementById('videoPlayer');
const videoWrapper = document.querySelector('.video-wrapper');
const statusEl = document.getElementById('status');
const guardStatePill = document.getElementById('guardStatePill');
const systemReadyBanner = document.getElementById('systemReadyBanner');
const faceEngineFrame = document.getElementById('faceEngineFrame');
const faceEngineArcFrame = document.getElementById('faceEngineArcFrame');
// Engine wajah aktif: 'faceapi' (face-api.js) atau 'arcface' (InsightFace ONNX)
let faceEngineMode = 'faceapi';
try { faceEngineMode = localStorage.getItem('faceEngineMode') || 'faceapi'; } catch (e) {}
const sourceLoadStatus = document.getElementById('sourceLoadStatus');
const recIndicator = document.getElementById('recIndicator');

// Sumber Kamera, DVR Builder & Profil
const tabBtns = document.querySelectorAll('.tab-btn');
const panels = document.querySelectorAll('.panel');
const savedCameraSelect = document.getElementById('savedCameraSelect');
const cameraNameInput = document.getElementById('cameraNameInput');
const cameraAutoConnectCheck = document.getElementById('cameraAutoConnectCheck');
const saveCameraBtn = document.getElementById('saveCameraBtn');
const deleteCameraBtn = document.getElementById('deleteCameraBtn');

const dvrBrandSelect = document.getElementById('dvrBrandSelect');
const dvrChannelSelect = document.getElementById('dvrChannelSelect');
const dvrStreamSelect = document.getElementById('dvrStreamSelect');
const dvrIpInput = document.getElementById('dvrIpInput');
const dvrPortInput = document.getElementById('dvrPortInput');
const dvrUserInput = document.getElementById('dvrUserInput');
const dvrPassInput = document.getElementById('dvrPassInput');
const dvrBrandHintText = document.getElementById('dvrBrandHintText');

const cctvUrlInput = document.getElementById('cctvUrlInput');
const connectCctvBtn = document.getElementById('connectCctvBtn');
const stopCctvBtn = document.getElementById('stopCctvBtn');
const startShareBtn = document.getElementById('startShareBtn');
const stopShareBtn = document.getElementById('stopShareBtn');
const youtubeUrlInput = document.getElementById('youtubeUrlInput');
const loadYoutubeBtn = document.getElementById('loadYoutubeBtn');
const stopYoutubeBtn = document.getElementById('stopYoutubeBtn');
const videoFileInput = document.getElementById('videoFileInput');
const uploadVideoBtn = document.getElementById('uploadVideoBtn');
const photoFileInput = document.getElementById('photoFileInput');
const analyzePhotoBtn = document.getElementById('analyzePhotoBtn');
const stopPhotoBtn = document.getElementById('stopPhotoBtn');
const liveSearchTargetsBox = document.getElementById('liveSearchTargets');
const liveSearchClearBtn = document.getElementById('liveSearchClearBtn');
const imageAnalysisBox = document.getElementById('imageAnalysisBox');
const imageAnalysisImg = document.getElementById('imageAnalysisImg');
const imageAnalysisList = document.getElementById('imageAnalysisList');
const startWebcamBtn = document.getElementById('startWebcamBtn');
const stopWebcamBtn = document.getElementById('stopWebcamBtn');

// Zona, Kemiripan Manual, Frame Vote & Scan Video
const enableZoneCheckbox = document.getElementById('enableZoneCheckbox');
const zonePositionSelect = document.getElementById('zonePositionSelect');
const drawZoneBtn = document.getElementById('drawZoneBtn');
const manualSnapBtn = document.getElementById('manualSnapBtn');
const faceSimilaritySlider = document.getElementById('faceSimilaritySlider');
const faceSimilarityInput = document.getElementById('faceSimilarityInput');
const faceSimilarityHint = document.getElementById('faceSimilarityHint');
const frameVoteInput = document.getElementById('frameVoteInput');
const searchTargetSelect = document.getElementById('searchTargetSelect');
const searchTargetFilter = document.getElementById('searchTargetFilter');
const scanVideoBtn = document.getElementById('scanVideoBtn');
const scanProgressWrap = document.getElementById('scanProgressWrap');
const scanProgressFill = document.getElementById('scanProgressFill');
const scanStatus = document.getElementById('scanStatus');
const scanPreviewBox = document.getElementById('scanPreviewBox');
const scanPreviewImg = document.getElementById('scanPreviewImg');
const scanPreviewTitle = document.getElementById('scanPreviewTitle');
const scanPreviewMeta = document.getElementById('scanPreviewMeta');
const scanResultsBox = document.getElementById('scanResultsBox');
const timestampList = document.getElementById('timestampList');
const saveSearchBtn = document.getElementById('saveSearchBtn');
const exportCsvBtn = document.getElementById('exportCsvBtn');
const savedSearchesContainer = document.getElementById('savedSearchesContainer');
const groupPhotoInput = document.getElementById('groupPhotoInput');
const detectGroupFacesBtn = document.getElementById('detectGroupFacesBtn');
const groupFaceStatus = document.getElementById('groupFaceStatus');
const groupFaceResults = document.getElementById('groupFaceResults');
const saveGroupFacesBtn = document.getElementById('saveGroupFacesBtn');
const groupCategorySelect = document.getElementById('groupCategorySelect');
const peopleNamesDatalist = document.getElementById('peopleNamesDatalist');

// Alert Config & Tes Email
const alertMasterToggle = document.getElementById('alertMasterToggle');
const alertMasterLabel = document.getElementById('alertMasterLabel');
const saveAlertConfigBtn = document.getElementById('saveAlertConfigBtn');
const testAudioBtn = document.getElementById('testAudioBtn');
const testEmailBtn = document.getElementById('testEmailBtn');
const testEmailStatus = document.getElementById('testEmailStatus');
const manualCleanupBtn = document.getElementById('manualCleanupBtn');

// Dataset & Events
const registerForm = document.getElementById('registerForm');
const regCategorySelect = document.getElementById('regCategorySelect');
const regNameInput = document.getElementById('regNameInput');
const regGroupInput = document.getElementById('regGroupInput');
const datasetGroupsDatalist = document.getElementById('datasetGroupsDatalist');
const groupFaceGroupInput = document.getElementById('groupFaceGroupInput');
const regSubmitBtn = document.getElementById('regSubmitBtn');
const datasetBaseFolderText = document.getElementById('datasetBaseFolderText');
const datasetProgressBox = document.getElementById('datasetProgressBox');
const datasetStepText = document.getElementById('datasetStepText');
const datasetProgressFill = document.getElementById('datasetProgressFill');
const datasetResultBanner = document.getElementById('datasetResultBanner');
const qualityAuditBox = document.getElementById('qualityAuditBox');
const datasetLogBox = document.getElementById('datasetLogBox');
const datasetSummary = document.getElementById('datasetSummary');
const eventFilterBar = document.getElementById('eventFilterBar');
const eventsFeed = document.getElementById('eventsFeed');
const clearEventsBtn = document.getElementById('clearEventsBtn');

// State AI & Konfigurasi
let faceMatcher = null;

// ===== Matcher kompatibel-faceapi untuk embedding ArcFace 512-d (cosine) =====
// findBestMatch() mengembalikan {label, distance} dengan distance = 1 - cosineSim
// sehingga distanceToSimilarityPct() menghasilkan cosineSim*100 — selaras dengan slider.
class ArcFaceMatcher {
    constructor(entries) {
        this.entries = (entries || []).map(e => ({
            name: e.name,
            vecs: (e.descs || e.descriptors || []).map(d => {
                const v = d instanceof Float32Array ? d : new Float32Array(d);
                let n = 0;
                for (let i = 0; i < v.length; i++) n += v[i] * v[i];
                n = Math.sqrt(n) || 1;
                for (let i = 0; i < v.length; i++) v[i] /= n;
                return v;
            })
        })).filter(e => e.vecs.length > 0);
    }
    findBestMatch(desc) {
        if (!this.entries.length) return { label: 'unknown', distance: 1, similarity: 0 };
        const q = desc instanceof Float32Array ? desc : new Float32Array(desc);
        let qn = 0;
        for (let i = 0; i < q.length; i++) qn += q[i] * q[i];
        qn = Math.sqrt(qn) || 1;
        let bestName = 'unknown', bestSim = -1;
        for (const e of this.entries) {
            for (const v of e.vecs) {
                let s = 0;
                for (let i = 0; i < q.length; i++) s += (q[i] / qn) * v[i];
                if (s > bestSim) { bestSim = s; bestName = e.name; }
            }
        }
        return { label: bestName, distance: 1 - bestSim, similarity: bestSim };
    }
}

function buildFaceMatcher(labeledDescriptors) {
    if (faceEngineMode === 'arcface') {
        const entries = (labeledDescriptors || []).map(l => ({ name: l.label, descs: l.descriptors || [] }));
        return entries.length ? new ArcFaceMatcher(entries) : null;
    }
    return labeledDescriptors.length > 0 ? new faceapi.FaceMatcher(labeledDescriptors, 0.99) : null;
}

// Namespace key vektor per engine — descriptor 128-d (face-api) & 512-d (arcface)
// tidak kompatibel, jadi disimpan terpisah agar bisa berganti engine tanpa hitung ulang.
function faceVectorKey(baseKey) {
    return faceEngineMode === 'arcface' ? `arcface/${baseKey}` : baseKey;
}
let objectDetector = null;
let objectEmbedder = null;
let courierDataset = [];
let animalDataset = [];
let objectDataset = [];
let datasetBaseDir = 'public\\datasets';
let vectorsCachePath = 'datasets_vectors.json';
let datasetGroupsMap = {};   // "category|name" -> nama grup
let datasetGroupNames = [];  // daftar nama grup unik

const SIMILARITY_STORAGE_KEY = 'ai_cctv_face_similarity_v1';
const FRAME_VOTE_STORAGE_KEY = 'ai_cctv_frame_vote_v1';
const CUSTOM_ZONE_STORAGE_KEY = 'ai_cctv_custom_zone_v1';
const LIVE_SEARCH_STORAGE_KEY = 'ai_cctv_live_targets_v1';

let faceSimilarityThreshold = 55;
let requiredConfirmFrames = 3;
let customZoneNorm = { x: 0.22, y: 0.15, w: 0.56, h: 0.75 };
let isDrawingZoneMode = false;
let dragStartPoint = null;

let camerasState = { autoConnectId: '', cameras: [] };
let activeRtspConnection = null;
let userManuallyStopped = false;
let lastVideoTimeSeen = -1;
let stalledTickCount = 0;

let currentSourceType = 'cctv';
let currentSourceLabel = 'CCTV / DVR';
let activeStream = null;
let hlsPlayer = null;
let isLoopRunning = false;
let isProcessingFrame = false;
let isRegisteringDataset = false;
let detectIntervalMs = 250;
let memoryPressureLevel = 0; // 0=normal, 1=waspada, 2=kritis — dari memory watchdog
let frameStartedAt = 0;
let activeScanResult = null;
let cachedAlertConfig = null;
let allEventsCache = [];
let activeEventFilter = 'all';
let liveSearchTargets = new Set();
let imageSourceAnalyzed = false;

const eventSaveCooldown = {};
const frameStreakMap = {};
const SAVE_COOLDOWN_MS = 10000;
let lastAudioPlayedAt = 0;

const yieldUI = () => new Promise(resolve => requestAnimationFrame(() => setTimeout(resolve, 20)));

// Retry loader model AI — mengatasi error transien "Failed to parse model JSON"
// saat file model belum selesai tersaji sempurna (mis. tepat setelah update/restart).
async function loadModelWithRetry(loader, label, attempts = 3) {
    return withRetry(loader, label, attempts, 1200);
}

// Helper retry generik untuk operasi async yang bisa gagal transien ("Failed to fetch").
async function withRetry(fn, label, attempts = 2, delayMs = 1000) {
    let lastErr = null;
    for (let i = 0; i < attempts; i++) {
        try {
            return await fn();
        } catch (e) {
            lastErr = e;
            if (i < attempts - 1) {
                try { appendDatasetLog(`⚠️ ${label} gagal (percobaan ${i + 1}/${attempts}): ${e.message} — mencoba ulang...`); } catch (_) {}
                await new Promise(r => setTimeout(r, delayMs * (i + 1)));
            }
        }
    }
    throw lastErr;
}

function escHtml(str) {
    return String(str ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

// ==========================================
// Progress global untuk proses yang lama
// ==========================================
const taskProgressWrap = document.getElementById('taskProgressWrap');
const taskProgressLabel = document.getElementById('taskProgressLabel');
const taskProgressFill = document.getElementById('taskProgressFill');

function showTaskProgress(label, pct = null) {
    if (!taskProgressWrap) return;
    taskProgressWrap.style.display = 'block';
    taskProgressLabel.innerText = label || 'Memproses...';
    if (pct === null || pct === undefined) {
        taskProgressFill.classList.add('indeterminate');
        taskProgressFill.style.width = '40%';
    } else {
        taskProgressFill.classList.remove('indeterminate');
        taskProgressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    }
}

function hideTaskProgress() {
    if (taskProgressWrap) taskProgressWrap.style.display = 'none';
}

// ===== Animasi progress Analisis Foto (determinate, tidak terlalu cepat) =====
let photoAnalysisResolve = null;
let photoAnimTimer = null;

// Ring progress melingkar di tengah foto saat identifikasi berjalan.
const photoScanRing = document.getElementById('photoScanRing');
const photoScanRingFg = document.getElementById('photoScanRingFg');
const photoScanRingPct = document.getElementById('photoScanRingPct');
const PHOTO_RING_C = 238.8; // 2π × r(38)

function setPhotoRingPct(pct) {
    if (!photoScanRingFg) return;
    const p = Math.max(0, Math.min(100, pct));
    photoScanRingFg.style.strokeDashoffset = String(PHOTO_RING_C * (1 - p / 100));
    if (photoScanRingPct) photoScanRingPct.innerText = Math.round(p) + '%';
}

function showPhotoRing() {
    if (!photoScanRing) return;
    photoScanRing.style.display = 'flex';
    setPhotoRingPct(0);
}

function hidePhotoRing() {
    if (photoScanRing) photoScanRing.style.display = 'none';
}

function startPhotoAnalysisAnimation() {
    showPhotoRing();
    if (photoAnimTimer) clearInterval(photoAnimTimer);
    let pct = 6;
    const t0 = Date.now();
    const stages = [
        [22, 'Memuat & normalisasi gambar...'],
        [45, 'Deteksi objek (COCO-SSD)...'],
        [68, 'Deteksi wajah multi-pass (anti-blur)...'],
        [85, 'Mencocokkan wajah ke dataset...'],
        [94, 'Menyusun hasil & menyimpan event...']
    ];
    photoAnimTimer = setInterval(() => {
        // merayap lambat ke 95% — tidak pernah meloncat langsung 100%
        pct = Math.min(95, pct + (96 - pct) * 0.045 + 0.12);
        setPhotoRingPct(pct);
        let label = stages[0][1];
        for (const [th, lb] of stages) if (pct >= th) label = lb;
        showTaskProgress(`🖼️ Analisis Foto — ${label}`, Math.round(pct));
    }, 160);
}

function stopPhotoAnalysisAnimation() {
    if (photoAnimTimer) { clearInterval(photoAnimTimer); photoAnimTimer = null; }
    hidePhotoRing();
}

async function finishPhotoAnalysisAnimation() {
    stopPhotoAnalysisAnimation();
    // Tampilkan ring di 92% lalu putar sampai 100% sebagai tanda selesai
    showPhotoRing();
    setPhotoRingPct(92);
    let p = 92;
    while (p < 100) {
        p = Math.min(100, p + 6);
        setPhotoRingPct(p);
        showTaskProgress('✅ Analisis Foto selesai', p);
        await yieldUI();
        await new Promise(r => setTimeout(r, 50));
    }
    await new Promise(r => setTimeout(r, 350));
    hidePhotoRing();
    hideTaskProgress();
}

// ==========================================
// 0. WEB WORKER ANTI-SLEEP TIMER (24/7 BACKGROUND)
// ==========================================
let workerTimer = null;
function createAntiSleepWorker() {
    const code = `
        let timer = null;
        self.onmessage = function(e) {
            if (e.data.cmd === 'start') {
                if (timer) clearInterval(timer);
                timer = setInterval(() => self.postMessage('tick'), e.data.interval || 250);
            } else if (e.data.cmd === 'stop') {
                if (timer) clearInterval(timer);
                timer = null;
            }
        };
    `;
    const blob = new Blob([code], { type: 'application/javascript' });
    return new Worker(URL.createObjectURL(blob));
}

// ==========================================
// 1. GENERATOR MEREK DVR & CHANNEL RTSP OTOMATIS
// ==========================================
const DVR_BRAND_TEMPLATES = {
    hikvision: {
        label: 'Hikvision / HiLook',
        hint: 'Hikvision / HiLook: Sub-Stream = Channels/X02 | Main-Stream = Channels/X01',
        build: ({ user, pass, ip, port, ch, stream }) => {
            const suffix = stream === 'main' ? '01' : '02';
            return `rtsp://${user}:${pass}@${ip}:${port}/Streaming/Channels/${ch}${suffix}`;
        }
    },
    dahua: {
        label: 'Dahua / Cooper / CP Plus',
        hint: 'Dahua / CP Plus: subtype=1 (Sub-Stream) | subtype=0 (Main-Stream)',
        build: ({ user, pass, ip, port, ch, stream }) => {
            const subtype = stream === 'main' ? '0' : '1';
            return `rtsp://${user}:${pass}@${ip}:${port}/cam/realmonitor?channel=${ch}&subtype=${subtype}`;
        }
    },
    xmeye: {
        label: 'Xiongmai / XMeye / DVR Umum',
        hint: 'Xiongmai / XMeye: stream=1.sdp (Sub-Stream) | stream=0.sdp (Main-Stream)',
        build: ({ rawUser, rawPass, ip, port, ch, stream }) => {
            const s = stream === 'main' ? '0' : '1';
            return `rtsp://${ip}:${port}/user=${rawUser}&password=${rawPass}&channel=${ch}&stream=${s}.sdp`;
        }
    },
    uniview: {
        label: 'Uniview (UNV)',
        hint: 'Uniview: unicast/cX/s1/live (Sub-Stream) | s0 (Main-Stream)',
        build: ({ user, pass, ip, port, ch, stream }) => {
            const s = stream === 'main' ? 's0' : 's1';
            return `rtsp://${user}:${pass}@${ip}:${port}/unicast/c${ch}/${s}/live`;
        }
    },
    tvt: {
        label: 'TVT / SPC / Provision-ISR',
        hint: 'TVT / SPC: chID=X&streamType=sub (Sub-Stream) | main (Main-Stream)',
        build: ({ user, pass, ip, port, ch, stream }) => {
            const sType = stream === 'main' ? 'main' : 'sub';
            return `rtsp://${user}:${pass}@${ip}:${port}/chID=${ch}&streamType=${sType}`;
        }
    },
    avtech: {
        label: 'Avtech',
        hint: 'Avtech: Channel 1 dimulai dari ch00_0, Channel 2 = ch00_1, dst.',
        build: ({ user, pass, ip, port, ch, stream }) => {
            if (stream === 'main') {
                return `rtsp://${user}:${pass}@${ip}:${port}/ONVIF/MediaInput?profile=def_profile${ch}`;
            }
            const idx = Math.max(0, Number(ch) - 1);
            return `rtsp://${user}:${pass}@${ip}:${port}/live/ch00_${idx}`;
        }
    },
    v380: {
        label: 'CCTV V380 / V380 Pro',
        hint: 'V380: ch00_1 (SD / Sub-Stream) | ch00_0 (HD / Main-Stream)',
        build: ({ user, pass, ip, port, ch, stream }) => {
            const s = stream === 'main' ? '0' : '1';
            const chIdx = String(Math.max(0, Number(ch) - 1)).padStart(2, '0');
            return `rtsp://${user}:${pass}@${ip}:${port}/live/ch${chIdx}_${s}`;
        }
    }
};

let lastAutoGeneratedName = '';

function initDvrBuilder() {
    dvrChannelSelect.innerHTML = '';
    for (let i = 1; i <= 32; i++) {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.innerText = `Channel ${i}`;
        dvrChannelSelect.appendChild(opt);
    }

    const rebuildUrl = () => {
        const brandKey = dvrBrandSelect.value;
        const tpl = DVR_BRAND_TEMPLATES[brandKey];
        if (!tpl) {
            dvrBrandHintText.innerHTML = '💡 Mode <b>URL Manual</b>: ketik/tempel URL RTSP langsung di bawah, atau pilih merek DVR di atas.';
            return;
        }

        dvrBrandHintText.innerHTML = `✅ <b>${tpl.label}</b> — ${tpl.hint}`;

        const rawUser = dvrUserInput.value.trim() || 'admin';
        const rawPass = dvrPassInput.value;
        const ip = dvrIpInput.value.trim() || '192.168.1.105';
        const port = dvrPortInput.value.trim() || '554';
        const ch = dvrChannelSelect.value || '1';
        const stream = dvrStreamSelect.value || 'sub';

        const generatedUrl = tpl.build({
            user: encodeURIComponent(rawUser),
            pass: encodeURIComponent(rawPass),
            rawUser,
            rawPass,
            ip,
            port,
            ch,
            stream
        });

        cctvUrlInput.value = generatedUrl;

        const suggestedName = `${tpl.label.split('/')[0].trim()} - Ch ${ch}`;
        const curName = cameraNameInput.value.trim();
        if (!curName || curName === lastAutoGeneratedName) {
            cameraNameInput.value = suggestedName;
            lastAutoGeneratedName = suggestedName;
        }
    };

    [dvrBrandSelect, dvrChannelSelect, dvrStreamSelect, dvrIpInput, dvrPortInput, dvrUserInput, dvrPassInput].forEach(el => {
        el.addEventListener('change', rebuildUrl);
        el.addEventListener('input', rebuildUrl);
    });

    cctvUrlInput.addEventListener('input', () => {
        dvrBrandSelect.value = 'custom';
        dvrBrandHintText.innerHTML = '✏️ <b>URL RTSP Custom/Manual</b> aktif.';
    });
}

function syncDvrFieldsFromRtspUrl(url) {
    if (!url || !url.startsWith('rtsp://')) {
        dvrBrandSelect.value = 'custom';
        return;
    }

    const safeDecode = (s) => {
        try { return decodeURIComponent(s || ''); } catch (e) { return s || ''; }
    };

    // Pola Xiongmai / XMeye
    const xmMatch = url.match(/^rtsp:\/\/([^:/]+):(\d+)\/user=([^&]*)&password=([^&]*)&channel=(\d+)&stream=(0|1)\.sdp/i);
    if (xmMatch) {
        dvrBrandSelect.value = 'xmeye';
        dvrIpInput.value = xmMatch[1];
        dvrPortInput.value = xmMatch[2];
        dvrUserInput.value = xmMatch[3];
        dvrPassInput.value = xmMatch[4];
        dvrChannelSelect.value = xmMatch[5];
        dvrStreamSelect.value = xmMatch[6] === '0' ? 'main' : 'sub';
        dvrBrandHintText.innerHTML = `✅ <b>${DVR_BRAND_TEMPLATES.xmeye.label}</b> — ${DVR_BRAND_TEMPLATES.xmeye.hint}`;
        return;
    }

    const stdMatch = url.match(/^rtsp:\/\/(?:([^:@]+)(?::([^@]*))?@)?([^:/]+)(?::(\d+))?(\/.*)$/i);
    if (!stdMatch) {
        dvrBrandSelect.value = 'custom';
        return;
    }

    dvrUserInput.value = safeDecode(stdMatch[1]) || 'admin';
    dvrPassInput.value = safeDecode(stdMatch[2]);
    dvrIpInput.value = stdMatch[3] || '';
    dvrPortInput.value = stdMatch[4] || '554';
    const pathPart = stdMatch[5] || '';

    let detectedBrand = 'custom';
    let ch = '1';
    let stream = 'sub';

    let m;
    if ((m = pathPart.match(/^\/Streaming\/Channels\/(\d+)(01|02)/i))) {
        detectedBrand = 'hikvision';
        ch = m[1];
        stream = m[2] === '01' ? 'main' : 'sub';
    } else if ((m = pathPart.match(/^\/cam\/realmonitor\?channel=(\d+)&subtype=(0|1)/i))) {
        detectedBrand = 'dahua';
        ch = m[1];
        stream = m[2] === '0' ? 'main' : 'sub';
    } else if ((m = pathPart.match(/^\/unicast\/c(\d+)\/(s0|s1)\/live/i))) {
        detectedBrand = 'uniview';
        ch = m[1];
        stream = m[2].toLowerCase() === 's0' ? 'main' : 'sub';
    } else if ((m = pathPart.match(/^\/chID=(\d+)&streamType=(main|sub)/i))) {
        detectedBrand = 'tvt';
        ch = m[1];
        stream = m[2].toLowerCase() === 'main' ? 'main' : 'sub';
    } else if ((m = pathPart.match(/^\/ONVIF\/MediaInput\?profile=def_profile(\d+)/i))) {
        detectedBrand = 'avtech';
        ch = m[1];
        stream = 'main';
    } else if ((m = pathPart.match(/^\/live\/ch(\d+)_(0|1)/i))) {
        detectedBrand = dvrBrandSelect.value === 'avtech' ? 'avtech' : 'v380';
        ch = String(parseInt(m[1], 10) + 1);
        stream = m[2] === '0' ? 'main' : 'sub';
    }

    dvrBrandSelect.value = detectedBrand;
    if (detectedBrand !== 'custom') {
        dvrChannelSelect.value = ch;
        dvrStreamSelect.value = stream;
        const tpl = DVR_BRAND_TEMPLATES[detectedBrand];
        dvrBrandHintText.innerHTML = `✅ <b>${tpl.label}</b> — ${tpl.hint}`;
    } else {
        dvrBrandHintText.innerHTML = '✏️ <b>URL RTSP Custom/Manual</b> aktif.';
    }
}

initDvrBuilder();

// ==========================================
// 2a. SCAN JARINGAN — deteksi CCTV/DVR (ONVIF)
// ==========================================
(function initCctvScan() {
    const scanBtn = document.getElementById('scanCctvBtn');
    const statusEl = document.getElementById('cctvScanStatus');
    const resultsEl = document.getElementById('cctvScanResults');
    if (!scanBtn || !statusEl || !resultsEl) return;

    scanBtn.addEventListener('click', async () => {
        scanBtn.disabled = true;
        scanBtn.innerText = 'Scanning...';
        statusEl.innerText = '⏳ Memindai jaringan lokal (port 80/554/8000/dll + probing ONVIF)... bisa memakan waktu 10-30 detik.';
        resultsEl.style.display = 'none';
        resultsEl.innerHTML = '';

        try {
            const res = await fetch('/api/network/scan');
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || 'Scan gagal.');

            const devices = data.devices || [];
            statusEl.innerText = devices.length
                ? `✅ ${devices.length} perangkat ONLINE dari ${data.scannedHosts || 0} host dipindai.`
                : `Tidak ada perangkat online terdeteksi (${data.scannedHosts || 0} host dipindai).`;

            devices.forEach((dev, i) => {
                const o = dev.onvif || {};
                const devName = [o.manufacturer, o.model].filter(Boolean).join(' ');
                const title = devName || dev.type || 'Perangkat';
                const meta = [
                    dev.vendor ? `Vendor: ${dev.vendor}` : null,
                    dev.mac ? `MAC: ${dev.mac}` : null
                ].filter(Boolean).join(' • ');
                const card = document.createElement('div');
                card.style.cssText = 'border:1px solid var(--border);border-radius:6px;padding:7px 9px;margin-bottom:6px;background:var(--card);cursor:pointer;';
                card.innerHTML =
                    `<div style="font-size:12px;font-weight:700;">${i + 1}. ${escHtml(title)} <span style="font-weight:400;color:var(--muted);font-size:10.5px;">${escHtml(dev.type || '')}</span></div>
                     <div style="font-size:11px;color:var(--muted);">${escHtml(dev.ip)}${meta ? ' • ' + escHtml(meta) : ''}</div>
                     <div style="font-size:10.5px;color:var(--subtle);margin-top:2px;word-break:break-word;">Port: ${escHtml(dev.portsLabel || dev.ports.join(', '))}</div>
                     <div style="font-size:10.5px;margin-top:2px;color:${/Bisa disambung/.test(dev.connect || '') ? 'var(--success)' : 'var(--warn)'};">${escHtml(dev.connect || '')}</div>
                     ${dev.rtspUrl ? `<div style="font-size:10.5px;color:var(--accent);word-break:break-all;margin-top:2px;">${escHtml(dev.rtspUrl)}</div>` : ''}`;
                card.addEventListener('click', () => {
                    if (dev.rtspUrl) {
                        cctvUrlInput.value = dev.rtspUrl;
                        cctvUrlInput.dispatchEvent(new Event('input'));
                        statusEl.innerText = `✅ URL RTSP diisi dari ${dev.ip}. Sesuaikan username/password lalu klik Hubungkan.`;
                    } else if (/CCTV|DVR|NVR/i.test(dev.type || '') || dev.onvif) {
                        dvrIpInput.value = dev.ip;
                        dvrIpInput.dispatchEvent(new Event('input'));
                        statusEl.innerText = `ℹ️ IP ${dev.ip} disalin ke kolom IP DVR — pilih merek & channel untuk membangun URL.`;
                    } else {
                        statusEl.innerText = `ℹ️ ${dev.ip} (${dev.type}) terdeteksi online — tidak ada URL yang bisa diisi otomatis.`;
                    }
                });
                resultsEl.appendChild(card);
            });
            if (devices.length) resultsEl.style.display = 'block';
        } catch (e) {
            statusEl.innerText = '❌ ' + e.message;
        } finally {
            scanBtn.disabled = false;
            scanBtn.innerText = '🔍 Scan Jaringan';
        }
    });
})();

// ==========================================
// 2. KONTROL KEMIRIPAN (1-100), FRAME VOTE & CUSTOM ZONE
// ==========================================
function distanceToSimilarityPct(distance) {
    return Math.max(0, Math.min(100, Math.round((1 - distance) * 100)));
}

function updateSimilarityThreshold(rawValue, persist = true) {
    let val = parseInt(rawValue, 10);
    if (isNaN(val)) val = 55;
    val = Math.max(1, Math.min(100, val));

    faceSimilarityThreshold = val;
    faceSimilaritySlider.value = String(val);
    faceSimilarityInput.value = String(val);

    if (val < 48) {
        faceSimilarityHint.innerText = `Longgar (${val}%)`;
        faceSimilarityHint.style.color = 'var(--warn)';
    } else if (val <= 62) {
        faceSimilarityHint.innerText = `Akurat (${val}%)`;
        faceSimilarityHint.style.color = 'var(--success)';
    } else {
        faceSimilarityHint.innerText = `Ketat (${val}%)`;
        faceSimilarityHint.style.color = 'var(--accent)';
    }

    if (persist) {
        try { localStorage.setItem(SIMILARITY_STORAGE_KEY, String(val)); } catch (e) {}
    }
}

(function initUserControls() {
    let savedSim = 55;
    try {
        const raw = localStorage.getItem(SIMILARITY_STORAGE_KEY);
        if (raw !== null && !isNaN(parseInt(raw, 10))) savedSim = parseInt(raw, 10);
    } catch (e) {}
    updateSimilarityThreshold(savedSim, false);

    faceSimilaritySlider.addEventListener('input', e => updateSimilarityThreshold(e.target.value, true));
    faceSimilarityInput.addEventListener('change', e => updateSimilarityThreshold(e.target.value, true));

    try {
        const savedVote = parseInt(localStorage.getItem(FRAME_VOTE_STORAGE_KEY), 10);
        if (!isNaN(savedVote) && savedVote >= 1 && savedVote <= 8) {
            requiredConfirmFrames = savedVote;
            frameVoteInput.value = String(savedVote);
        }
    } catch (e) {}

    frameVoteInput.addEventListener('change', e => {
        let v = parseInt(e.target.value, 10);
        if (isNaN(v)) v = 3;
        v = Math.max(1, Math.min(8, v));
        requiredConfirmFrames = v;
        frameVoteInput.value = String(v);
        try { localStorage.setItem(FRAME_VOTE_STORAGE_KEY, String(v)); } catch (err) {}
    });

    try {
        const savedZone = JSON.parse(localStorage.getItem(CUSTOM_ZONE_STORAGE_KEY));
        if (savedZone && typeof savedZone.w === 'number' && savedZone.w > 0.05) {
            customZoneNorm = savedZone;
        }
    } catch (e) {}

    // Pilihan engine wajah — ganti mode lalu muat ulang agar semua state konsisten
    const faceEngineSelect = document.getElementById('faceEngineSelect');
    if (faceEngineSelect) {
        faceEngineSelect.value = faceEngineMode;
        faceEngineSelect.addEventListener('change', () => {
            const mode = faceEngineSelect.value === 'arcface' ? 'arcface' : 'faceapi';
            if (mode === faceEngineMode) return;
            if (!confirm(mode === 'arcface'
                ? 'Ganti engine wajah ke InsightFace ArcFace (ONNX)?\n\n• Akurasi pengenalan lebih tinggi\n• Model ~16MB sudah tersedia offline\n• Vektor dataset lama tetap tersimpan — engine baru menghitung vektornya sendiri\n\nHalaman akan dimuat ulang.'
                : 'Kembali ke engine Face-API.js?\n\nHalaman akan dimuat ulang.')) return;
            try { localStorage.setItem('faceEngineMode', mode); } catch (e) {}
            location.reload();
        });
    }

    try {
        const savedTargets = JSON.parse(localStorage.getItem(LIVE_SEARCH_STORAGE_KEY));
        if (Array.isArray(savedTargets)) liveSearchTargets = new Set(savedTargets.filter(n => typeof n === 'string'));
    } catch (e) {}
})();

// ==========================================
// 2b. TARGET PENCAARIAN LIVE (FILTER NAMA ORANG)
// ==========================================
function isLiveSearchTarget(name) {
    return liveSearchTargets.size === 0 || liveSearchTargets.has(name);
}

function persistLiveSearchTargets() {
    try { localStorage.setItem(LIVE_SEARCH_STORAGE_KEY, JSON.stringify([...liveSearchTargets])); } catch (e) {}
}

function renderLiveSearchTargets(people) {
    liveSearchTargetsBox.innerHTML = '';
    if (!people || people.length === 0) {
        liveSearchTargetsBox.innerHTML = '<span style="color:var(--muted);">Belum ada data orang terdaftar.</span>';
        return;
    }

    const makeTargetCheckbox = (labelText, names, title) => {
        const label = document.createElement('label');
        label.style.cssText = 'display:inline-flex;align-items:center;gap:3px;cursor:pointer;white-space:nowrap;';
        const cb = document.createElement('input');
        cb.type = 'checkbox';
        const selectedCount = names.filter(n => liveSearchTargets.has(n)).length;
        cb.checked = selectedCount === names.length && names.length > 0;
        cb.indeterminate = selectedCount > 0 && selectedCount < names.length;
        if (title) cb.title = title;
        cb.addEventListener('change', () => {
            names.forEach(n => {
                if (cb.checked) liveSearchTargets.add(n);
                else liveSearchTargets.delete(n);
            });
            persistLiveSearchTargets();
            renderLiveSearchTargets(people);
        });
        label.appendChild(cb);
        label.appendChild(document.createTextNode(labelText));
        return label;
    };

    // Checkbox per GRUP — sekali centang = semua anggota grup ikut terpilih
    const groupMembers = {};
    people.forEach(p => {
        const g = datasetGroupOf('people', p.name);
        if (g) {
            if (!groupMembers[g]) groupMembers[g] = [];
            groupMembers[g].push(p.name);
        }
    });
    Object.keys(groupMembers).sort((a, b) => a.localeCompare(b)).forEach(g => {
        const members = groupMembers[g];
        const el = makeTargetCheckbox(`👥 ${g} (${members.length})`, members, `Pilih semua anggota grup ${g}`);
        el.style.border = '1px solid rgba(139,92,246,0.45)';
        el.style.borderRadius = '999px';
        el.style.padding = '1px 7px';
        liveSearchTargetsBox.appendChild(el);
    });

    // Checkbox per orang
    people.forEach(p => {
        liveSearchTargetsBox.appendChild(makeTargetCheckbox(p.name, [p.name]));
    });
}

// Filter cepat pada dropdown target pencarian (nama orang/benda)
function applySearchTargetFilter() {
    if (!searchTargetFilter || !searchTargetSelect) return;
    const q = searchTargetFilter.value.trim().toLowerCase();
    Array.from(searchTargetSelect.options).forEach(opt => {
        if (!opt.value) { opt.hidden = false; opt.disabled = false; return; }
        const match = !q || (opt.textContent || '').toLowerCase().includes(q);
        opt.hidden = !match;
        opt.disabled = !match;
    });
}
if (searchTargetFilter) {
    searchTargetFilter.addEventListener('input', applySearchTargetFilter);
}

liveSearchClearBtn.addEventListener('click', () => {
    liveSearchTargets.clear();
    persistLiveSearchTargets();
    liveSearchTargetsBox.querySelectorAll('input[type="checkbox"]').forEach(cb => { cb.checked = false; });
});

drawZoneBtn.addEventListener('click', () => {
    const overlay = videoWrapper.querySelector('canvas');
    if (!overlay) return alert('Putar kamera atau video terlebih dahulu sebelum menggambar zona.');

    isDrawingZoneMode = !isDrawingZoneMode;
    if (isDrawingZoneMode) {
        zonePositionSelect.value = 'custom';
        enableZoneCheckbox.checked = true;
        overlay.style.pointerEvents = 'auto';
        overlay.style.cursor = 'crosshair';
        drawZoneBtn.innerText = '✅ Selesai Gambar (Klik & Seret di Video)';
    } else {
        overlay.style.pointerEvents = 'none';
        overlay.style.cursor = 'default';
        drawZoneBtn.innerText = '✏️ Gambar Zona di Layar';
    }
});

function attachZoneDrawingHandlers(overlay) {
    overlay.addEventListener('mousedown', (e) => {
        if (!isDrawingZoneMode) return;
        const rect = overlay.getBoundingClientRect();
        dragStartPoint = {
            x: (e.clientX - rect.left) / rect.width,
            y: (e.clientY - rect.top) / rect.height
        };
    });

    overlay.addEventListener('mousemove', (e) => {
        if (!isDrawingZoneMode || !dragStartPoint) return;
        const rect = overlay.getBoundingClientRect();
        const curX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const curY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        customZoneNorm = {
            x: Math.min(dragStartPoint.x, curX),
            y: Math.min(dragStartPoint.y, curY),
            w: Math.max(0.05, Math.abs(curX - dragStartPoint.x)),
            h: Math.max(0.05, Math.abs(curY - dragStartPoint.y))
        };
    });

    overlay.addEventListener('mouseup', () => {
        if (!isDrawingZoneMode || !dragStartPoint) return;
        dragStartPoint = null;
        isDrawingZoneMode = false;
        overlay.style.pointerEvents = 'none';
        overlay.style.cursor = 'default';
        drawZoneBtn.innerText = '✏️ Gambar Zona di Layar';
        try { localStorage.setItem(CUSTOM_ZONE_STORAGE_KEY, JSON.stringify(customZoneNorm)); } catch (e) {}
    });
}

// ==========================================
// 3. AUDIO ALARM (SIRINE WEB AUDIO & SAPAAN TTS)
// ==========================================
function playSecuritySiren(durationMs = 2600) {
    try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const ctx = new AudioCtx();
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sawtooth';
        gain.gain.value = 0.25;
        osc.connect(gain);
        gain.connect(ctx.destination);

        const now = ctx.currentTime;
        osc.frequency.setValueAtTime(680, now);
        osc.frequency.linearRampToValueAtTime(1250, now + 0.65);
        osc.frequency.linearRampToValueAtTime(680, now + 1.30);
        osc.frequency.linearRampToValueAtTime(1250, now + 1.95);
        osc.frequency.linearRampToValueAtTime(680, now + 2.60);

        osc.start(now);
        osc.stop(now + durationMs / 1000);
    } catch (e) {}
}

function speakIndonesian(text) {
    if (!('speechSynthesis' in window) || !text) return;
    try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = 'id-ID';
        utter.rate = 1.0;
        window.speechSynthesis.speak(utter);
    } catch (e) {}
}

function triggerLocalAudioResponse(category) {
    if (!cachedAlertConfig || !cachedAlertConfig.isCurrentlyAlerting) return;
    const audioCfg = cachedAlertConfig.audio || {};
    const now = Date.now();
    if (now - lastAudioPlayedAt < 12000) return;

    if (category === 'intruder' && audioCfg.sirenEnabled) {
        lastAudioPlayedAt = now;
        playSecuritySiren(2600);
    } else if (category === 'courier' && audioCfg.courierTtsEnabled) {
        lastAudioPlayedAt = now;
        speakIndonesian(audioCfg.courierPhrase || 'Halo kurir, silakan letakkan paket di teras. Terima kasih.');
    }
}

testAudioBtn.addEventListener('click', () => {
    playSecuritySiren(1500);
    setTimeout(() => {
        const phrase = document.getElementById('courierPhrase').value.trim() || 'Halo kurir, silakan letakkan paket di teras. Terima kasih.';
        speakIndonesian(phrase);
    }, 1700);
});

// ==========================================
// 4. LOG DATASET & FACE ENGINE ISOLATED
// ==========================================
function appendDatasetLog(message, clearFirst = false) {
    const now = new Date().toLocaleTimeString('id-ID');
    const line = `<div>[${now}] ${escHtml(message)}</div>`;
    if (clearFirst) datasetLogBox.innerHTML = line;
    else datasetLogBox.innerHTML += line;
    datasetLogBox.scrollTop = datasetLogBox.scrollHeight;
}

function renderAuditReportItem(report, deleteActionHtml = '') {
    qualityAuditBox.style.display = 'flex';
    const div = document.createElement('div');
    div.className = `audit-item ${report.passed ? 'pass' : 'fail'}`;
    const statusBadge = report.passed
        ? `<span style="color:var(--success);font-weight:700;">✅ LOLOS SYARAT DATASET</span>`
        : `<span style="color:var(--danger);font-weight:700;">❌ TIDAK MEMENUHI SYARAT</span>`;

    const faceMetric = report.faceDetails
        ? ` • Wajah: <b>${report.faceDetails.faceCount}</b>` +
          (report.faceDetails.faceSize ? ` (${report.faceDetails.faceSize}, yakin ${report.faceDetails.faceScore}%)` : '')
        : '';

    div.innerHTML =
        `<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">` +
        `<span><b>${escHtml(report.fileName)}</b> — ${statusBadge}</span>${deleteActionHtml}` +
        `</div>` +
        `<div style="color:var(--subtle);margin-top:3px;">` +
        `Resolusi: <b>${escHtml(report.width)}×${escHtml(report.height)} px</b> • Kecerahan: <b>${escHtml(report.brightness)}/255</b> • Ketajaman: <b>${escHtml(report.sharpness)}</b>${faceMetric}` +
        `</div>` +
        (report.reasons.length > 0
            ? `<div style="color:var(--danger);margin-top:3px;">Alasan: ${report.reasons.map(escHtml).join(' | ')}</div>`
            : '');
    qualityAuditBox.appendChild(div);
}

function updateTargetFolderPreview() {
    const cat = regCategorySelect.value || 'people';
    const rawName = (regNameInput.value || '').trim().replace(/[^a-zA-Z0-9 _-]/g, '');
    const folderPreview = rawName
        ? `${datasetBaseDir}\\${cat}\\${rawName}\\`
        : `${datasetBaseDir}\\${cat}\\<Nama_Target>\\`;
    datasetBaseFolderText.innerHTML =
        `<code>${folderPreview}</code><br>` +
        `🗂️ <b>Cache Vektor AI:</b> <code>${vectorsCachePath}</code>`;
}

regCategorySelect.addEventListener('change', updateTargetFolderPreview);
regNameInput.addEventListener('input', updateTargetFolderPreview);

function activeFaceEngineFrame() {
    return faceEngineMode === 'arcface' ? faceEngineArcFrame : faceEngineFrame;
}

async function getIsolatedFaceEngine() {
    const frame = activeFaceEngineFrame();
    if (frame && frame.contentWindow && frame.contentWindow.FaceEngineAPI) {
        return frame.contentWindow.FaceEngineAPI;
    }
    if (frame) {
        await new Promise((resolve) => {
            frame.addEventListener('load', resolve, { once: true });
        });
    }
    return frame && frame.contentWindow ? frame.contentWindow.FaceEngineAPI : null;
}

// ==========================================
// 5. BOOT SISTEM & AUTO-CONNECT KAMERA
// ==========================================
async function bootSystem() {
    try {
        if (typeof tf === 'undefined') throw new Error('Library tf.min.js gagal dimuat.');
        if (typeof cocoSsd === 'undefined') throw new Error('Library coco-ssd.min.js gagal dimuat.');
        if (typeof mobilenet === 'undefined') throw new Error('Library mobilenet.min.js gagal dimuat.');
        if (typeof faceapi === 'undefined') throw new Error('Library face-api.min.js gagal dimuat.');

        appendDatasetLog('Memulai pemuatan model AI lokal...', true);
        showTaskProgress('Memuat model wajah (1/4)...', 10);

        statusEl.innerText = 'Memuat Model Wajah (1/4)...';
        await yieldUI();
        const faceEngine = await getIsolatedFaceEngine();
        if (!faceEngine) throw new Error('Face engine iframe tidak tersedia.');
        const feInfo = await faceEngine.ensureReady();
        appendDatasetLog(`✔️ Engine Wajah ${faceEngineMode === 'arcface' ? 'InsightFace ArcFace' : 'Face-API'} siap (${feInfo.backend}).`);

        showTaskProgress('Memuat COCO-SSD (2/4)...', 30);
        statusEl.innerText = 'Memuat COCO-SSD (2/4)...';
        await yieldUI();
        objectDetector = await loadModelWithRetry(
            () => cocoSsd.load({ modelUrl: '/models/coco-ssd/model.json' }),
            'COCO-SSD'
        );
        appendDatasetLog('✔️ Model COCO-SSD siap.');

        showTaskProgress('Memuat MobileNet (3/4)...', 50);
        statusEl.innerText = 'Memuat MobileNet (3/4)...';
        await yieldUI();
        objectEmbedder = await loadModelWithRetry(
            () => mobilenet.load({ version: 2, alpha: 1.0, modelUrl: '/models/mobilenet/model.json' }),
            'MobileNet'
        );
        appendDatasetLog('✔️ Model MobileNet v2 siap.');

        showTaskProgress('Memuat Dataset & Konfigurasi (4/4)...', 70);
        statusEl.innerText = 'Memuat Dataset & Konfigurasi (4/4)...';
        await yieldUI();
        await withRetry(() => loadDatasets(), 'Memuat dataset & vektor AI', 2);
        await withRetry(() => loadCamerasList(), 'Memuat daftar kamera', 2);
        await withRetry(() => loadAlertConfig(), 'Memuat konfigurasi alert', 2);
        await withRetry(() => refreshEventsFeed(), 'Memuat log kejadian', 2);
        await withRetry(() => loadSavedSearches(), 'Memuat riwayat pencarian', 2);
        showTaskProgress('Menyalakan engine deteksi & memuat riwayat...', 90);
        startDetectionEngine();
        startTelegramCommandPoller();

        setInterval(async () => {
            try {
                const res = await fetch('/api/alert-config');
                if (res.ok) {
                    const latest = await res.json();
                    cachedAlertConfig = latest;
                    updateGuardBadgeUI(latest);
                }
            } catch (e) {}
        }, 15000);

        statusEl.innerText = '✅ Sistem AI Ready (24/7)';
        statusEl.style.color = '#10b981';
        statusEl.style.borderColor = '#10b981';
        systemReadyBanner.style.display = 'flex';
        hideTaskProgress();
        appendDatasetLog(`✅ SISTEM READY! Kemiripan: ${faceSimilarityThreshold}%, Frame Vote: ${requiredConfirmFrames}x`);

        if (camerasState.autoConnectId) {
            const autoCam = camerasState.cameras.find(c => c.id === camerasState.autoConnectId);
            if (autoCam) {
                savedCameraSelect.value = autoCam.id;
                cameraNameInput.value = autoCam.name;
                cctvUrlInput.value = autoCam.rtspUrl;
                syncDvrFieldsFromRtspUrl(autoCam.rtspUrl);
                cameraAutoConnectCheck.checked = true;
                connectRtspCamera(autoCam.rtspUrl, autoCam.name);
            }
        }
    } catch (err) {
        console.error('Detail error model AI:', err);
        statusEl.innerText = `❌ Error: ${err.message}`;
        statusEl.style.color = '#ef4444';
        hideTaskProgress();
        appendDatasetLog(`❌ Gagal inisialisasi: ${err.message}`);
    }
}
bootSystem();

// ==========================================
// 6. AUDIT KUALITAS FOTO & DATASET
// ==========================================
function loadFileToImage(file) {
    return new Promise((resolve, reject) => {
        const objectUrl = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => { URL.revokeObjectURL(objectUrl); resolve(img); };
        img.onerror = () => { URL.revokeObjectURL(objectUrl); reject(new Error(`File "${file.name}" rusak.`)); };
        img.src = objectUrl;
    });
}

const HEIC_EXT_RE = /\.(heic|heif)$/i;
const HEIC_MIMES = new Set(['image/heic', 'image/heif', 'image/heic-sequence', 'image/heif-sequence']);
function isHeicFile(file) {
    const t = (file.type || '').toLowerCase();
    return HEIC_MIMES.has(t) || HEIC_EXT_RE.test(file.name || '');
}

// Decoder cadangan: libheif-js (wasm) langsung — versi jauh lebih baru dari
// decoder bawaan heic2any, sanggup membaca varian HEIC yang ditolak heic2any
// (ERR_LIBHEIF format not supported).
async function decodeHeicWithLibheif(file) {
    const mod = await (typeof libheif === 'function' ? libheif() : libheif);
    await mod.ready;
    const buffer = new Uint8Array(await file.arrayBuffer());
    const decoder = new mod.HeifDecoder();
    const images = decoder.decode(buffer);
    if (!images || !images.length) throw new Error('Tidak ada gambar di dalam file HEIC.');
    const image = images[0];
    const width = image.get_width();
    const height = image.get_height();
    let rgba;
    try {
        ({ data: rgba } = await new Promise((resolve, reject) => {
            image.display({ data: new Uint8ClampedArray(width * height * 4), width, height }, d =>
                d ? resolve(d) : reject(new Error('libheif gagal mendekode gambar')));
        }));
    } finally {
        try { for (const im of images) im.free(); decoder.decoder.delete(); } catch (e) {}
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').putImageData(new ImageData(rgba, width, height), 0, 0);
    return await new Promise((resolve, reject) =>
        canvas.toBlob(b => b ? resolve(b) : reject(new Error('Gagal membuat JPEG dari HEIC')), 'image/jpeg', 0.92));
}

// Ubah HEIC/HEIF → JPEG supaya bisa diaudit & diupload browser.
// Return { img, file }: img untuk diproses AI, file = File JPEG hasil konversi
// (untuk non-HEIC dikembalikan apa adanya).
async function prepareDatasetImage(file) {
    if (!isHeicFile(file)) {
        let img;
        try {
            img = await createImageBitmap(file);
        } catch (e) {
            img = await loadFileToImage(file);
        }
        return { img, file };
    }
    const jpegName = file.name.replace(HEIC_EXT_RE, '') + '.jpg';
    let lastErr = null;

    // 1) Decode native — menangani file .heic yang sebenarnya AVIF/JPEG
    try {
        const img = await createImageBitmap(file);
        return { img, file };
    } catch (e) { lastErr = e; }

    // 2) heic2any (libheif lama, cepat untuk HEIC standar)
    let jpegBlob = null;
    if (typeof heic2any === 'function') {
        try {
            const converted = await heic2any({ blob: file, toType: 'image/jpeg', quality: 0.92 });
            jpegBlob = Array.isArray(converted) ? converted[0] : converted;
        } catch (e) { lastErr = e; }
    }

    // 3) libheif-js wasm terbaru — fallback untuk varian yang ditolak heic2any
    if (!jpegBlob && typeof libheif !== 'undefined') {
        try {
            jpegBlob = await decodeHeicWithLibheif(file);
        } catch (e) { lastErr = e; }
    }

    if (!jpegBlob) {
        throw new Error(`File "${file.name}" (${lastErr ? lastErr.message : 'format tidak didukung'}) tidak bisa dikonversi. Coba ubah ke JPG/PNG di perangkat.`);
    }
    const jpegFile = new File([jpegBlob], jpegName, { type: 'image/jpeg' });
    const img = await createImageBitmap(jpegBlob);
    return { img, file: jpegFile };
}

// ===== Augmentasi dataset offline (tanpa model generatif) =====
// Variasi geometris & fotometrik standar untuk dataset wajah/objek:
// flip cermin, rotasi, shear (kesan miring), zoom, dan koreksi cahaya.
// Semua diproses via Canvas 2D — instan, 100% offline, tanpa server/model tambahan.
const AUGMENT_OPS = [
    { type: 'flip', label: 'Cermin (sisi berlawanan)' },
    { type: 'rot', deg: 9, scale: 1.18, label: 'Miring kanan 9°' },
    { type: 'shear', k: 0.16, scale: 1.12, label: 'Pandangan menyamping kiri' },
    { type: 'bright', f: 1.15, c: 1.03, label: 'Cahaya terang' },
    { type: 'rot', deg: -9, scale: 1.18, label: 'Miring kiri 9°' },
    { type: 'shear', k: -0.16, scale: 1.12, label: 'Pandangan menyamping kanan' },
    { type: 'bright', f: 0.82, c: 1.06, s: 0.95, label: 'Cahaya redup' },
    { type: 'zoom', z: 0.08, label: 'Framing zoom dekat' },
    { type: 'rot', deg: 14, scale: 1.22, label: 'Miring kanan 14°' },
    { type: 'shear', k: 0.1, scale: 1.1, label: 'Pandangan menyamping kiri ringan' },
    { type: 'bright', f: 1.05, c: 1.18, s: 1.05, label: 'Kontras tinggi' },
    { type: 'zoom', z: 0.14, label: 'Framing zoom sangat dekat' }
];

async function generateAugmentedFiles(img, baseName, count) {
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const out = [];
    if (!w || !h || count <= 0) return out;
    const stem = (baseName || 'foto').replace(/\.[^.]+$/, '');
    for (let i = 0; i < count; i++) {
        const op = AUGMENT_OPS[i % AUGMENT_OPS.length];
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        ctx.save();
        if (op.type === 'zoom') {
            const zx = op.z, zy = op.z * (i % 2 ? 0.6 : 1);
            ctx.drawImage(img, zx * w, zy * h, w * (1 - 2 * zx), h * (1 - 2 * zy), 0, 0, w, h);
        } else {
            const cx = w / 2, cy = h / 2;
            if (op.type === 'flip') {
                ctx.translate(w, 0); ctx.scale(-1, 1);
            } else if (op.type === 'rot') {
                ctx.translate(cx, cy); ctx.rotate(op.deg * Math.PI / 180);
                ctx.scale(op.scale || 1.15, op.scale || 1.15);
                ctx.translate(-cx, -cy);
            } else if (op.type === 'shear') {
                ctx.translate(cx, cy); ctx.transform(1, 0, op.k, 1, 0, 0);
                ctx.scale(op.scale || 1.1, op.scale || 1.1);
                ctx.translate(-cx, -cy);
            } else if (op.type === 'bright') {
                ctx.filter = `brightness(${op.f}) contrast(${op.c || 1}) saturate(${op.s || 1})`;
            }
            ctx.drawImage(img, 0, 0, w, h);
        }
        ctx.restore();
        const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.92));
        if (blob) {
            const safeLabel = (op.label || `var${i + 1}`).replace(/[^a-z0-9]+/gi, '_').slice(0, 30);
            out.push({
                img: canvas,
                file: new File([blob], `${stem}_${safeLabel}.jpg`, { type: 'image/jpeg' }),
                label: op.label || `Varian ${i + 1}`
            });
        }
    }
    return out;
}

function loadUrlToImage(url) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error(`Gagal memuat ${url}`));
        img.src = url;
    });
}

function prepareNormalizedCanvas(img, maxDim, upscaleSmall = false) {
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const canvas = document.createElement('canvas');
    const longest = Math.max(w, h);
    // upscaleSmall: gambar kecil di-scale UP ke maxDim agar deteksi wajah
    // tetap mendapat input resolusi yang cukup (bukan hanya mengecilkan).
    const scale = (upscaleSmall && longest < maxDim)
        ? maxDim / longest
        : (longest > maxDim ? maxDim / longest : 1);
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas;
}

function measureImageClarity(img) {
    const sample = prepareNormalizedCanvas(img, 256);
    const w = sample.width;
    const h = sample.height;
    const ctx = sample.getContext('2d', { willReadFrequently: true });
    const data = ctx.getImageData(0, 0, w, h).data;

    const gray = new Float32Array(w * h);
    let lumSum = 0;
    for (let i = 0, p = 0; i < data.length; i += 4, p++) {
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        gray[p] = lum;
        lumSum += lum;
    }
    const brightness = Math.round(lumSum / (w * h));

    let lapSum = 0, lapSqSum = 0, count = 0;
    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const idx = y * w + x;
            const lap = 4 * gray[idx] - gray[idx - 1] - gray[idx + 1] - gray[idx - w] - gray[idx + w];
            lapSum += lap;
            lapSqSum += lap * lap;
            count++;
        }
    }
    const mean = count > 0 ? lapSum / count : 0;
    const sharpness = Math.round(count > 0 ? (lapSqSum / count) - (mean * mean) : 0);
    return { brightness, sharpness };
}

async function auditPhotoForDataset(img, fileName, category) {
    const origW = img.naturalWidth || img.width;
    const origH = img.naturalHeight || img.height;
    const { brightness, sharpness } = measureImageClarity(img);
    const reasons = [];

    // Foto kecil tidak langsung ditolak — di-upscale dulu untuk analisis.
    // Hanya gambar yang terlalu ekstrem (sisi terkecil <60px) yang tetap ditolak.
    const MIN_DATASET_DIM = 200;
    const HARD_MIN_DIM = 60;
    if (Math.min(origW, origH) < HARD_MIN_DIM) {
        reasons.push(`Resolusi terlalu kecil (${origW}×${origH} px, min ${HARD_MIN_DIM}px sisi terkecil — terlalu ekstrim untuk di-upscale).`);
    } else if (origW < MIN_DATASET_DIM || origH < MIN_DATASET_DIM) {
        // Upscale ke minimal 200px efektif — detail wajah tetap dijaga cek 80px di engine
    }
    if (brightness < 40) reasons.push(`Foto terlalu gelap (${brightness}/255).`);
    else if (brightness > 240) reasons.push(`Foto terlalu silau (${brightness}/255).`);
    if (sharpness < 25) reasons.push(`Foto buram (ketajaman ${sharpness}, min 25).`);

    if (category === 'people') {
        // upscaleSmall=true: foto resolusi rendah di-scale UP agar wajah terdeteksi
        const normalizedCanvas = prepareNormalizedCanvas(img, 640, true);
        const faceEngine = await getIsolatedFaceEngine();
        const faceRes = await faceEngine.analyzeFacePhoto(normalizedCanvas.toDataURL('image/jpeg', 0.92), origW, origH);
        if (!faceRes.ok) reasons.push(faceRes.reason);
        const passed = reasons.length === 0 && faceRes.ok;
        return { passed, fileName, width: origW, height: origH, brightness, sharpness, reasons, faceDetails: faceRes, vector: passed ? faceRes.descriptor : null };
    } else {
        const emb = extractEmbedding(prepareNormalizedCanvas(img, 224));
        const passed = reasons.length === 0;
        return { passed, fileName, width: origW, height: origH, brightness, sharpness, reasons, faceDetails: null, vector: passed ? Array.from(emb) : null };
    }
}

function extractEmbedding(media) {
    const act = objectEmbedder.infer(media, true);
    const copy = new Float32Array(act.dataSync());
    act.dispose();
    return copy;
}

function cosineSimilarity(a, b) {
    let dot = 0, nA = 0, nB = 0;
    for (let i = 0; i < a.length; i++) {
        dot += a[i] * b[i];
        nA += a[i] * a[i];
        nB += b[i] * b[i];
    }
    return dot / (Math.sqrt(nA) * Math.sqrt(nB));
}

window.deleteSingleDatasetFile = async (category, name, filename) => {
    if (!confirm(`Hapus file "${filename}" dari folder dataset "${name}"?`)) return;
    const res = await fetch(`/api/datasets/${encodeURIComponent(category)}/${encodeURIComponent(name)}/${encodeURIComponent(filename)}`, { method: 'DELETE' });
    const data = await res.json();
    appendDatasetLog(`🗑️ ${data.message}`);
    await loadDatasets();
};

window.deleteDatasetTarget = async (category, name) => {
    if (!confirm(`Hapus target "${name}" beserta foldernya dari dataset?`)) return;
    const res = await fetch(`/api/datasets/${encodeURIComponent(category)}/${encodeURIComponent(name)}`, { method: 'DELETE' });
    const data = await res.json();
    datasetResultBanner.style.display = 'none';
    appendDatasetLog(`🗑️ ${data.message || `Target "${name}" dihapus.`}`);
    await loadDatasets();
};

// ===== Grup Dataset (tag opsional per target) =====
async function loadDatasetGroups() {
    try {
        const res = await fetch('/api/dataset-groups');
        if (!res.ok) return;
        const data = await res.json();
        datasetGroupsMap = data.assignments || {};
        datasetGroupNames = Array.isArray(data.groups) ? data.groups : [];
    } catch (e) {}
    if (datasetGroupsDatalist) {
        datasetGroupsDatalist.innerHTML = '';
        datasetGroupNames.forEach(g => {
            const opt = document.createElement('option');
            opt.value = g;
            datasetGroupsDatalist.appendChild(opt);
        });
    }
}

function datasetGroupOf(category, name) {
    return datasetGroupsMap[`${category}|${name}`] || '';
}

async function assignDatasetGroup(category, name, group) {
    group = String(group || '').trim().replace(/[^\w \-.]/g, '').replace(/\s+/g, ' ').slice(0, 60);
    const res = await fetch('/api/dataset-groups', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ category, name, group })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || 'Gagal menyimpan grup.');
    const key = `${category}|${name}`;
    if (group) datasetGroupsMap[key] = group;
    else delete datasetGroupsMap[key];
    if (group && !datasetGroupNames.includes(group)) {
        datasetGroupNames.push(group);
        datasetGroupNames.sort((a, b) => a.localeCompare(b));
        if (datasetGroupsDatalist) {
            const opt = document.createElement('option');
            opt.value = group;
            datasetGroupsDatalist.appendChild(opt);
        }
    }
}

window.editDatasetGroup = async (category, name, currentGroup) => {
    const input = prompt(`Grup untuk "${name}" (kosongkan untuk menghapus grup):`, currentGroup || '');
    if (input === null) return;
    const group = input.trim().replace(/\s+/g, ' ').slice(0, 60);
    try {
        await assignDatasetGroup(category, name, group);
        appendDatasetLog(`🏷️ "${name}" ${group ? `→ grup "${group}"` : 'grup dihapus'}.`);
        await loadDatasets(false);
    } catch (e) {
        alert(e.message);
    }
};

function renderDatasetSummary(people, couriers, animals, objects) {
    const categories = [
        { key: 'people', label: '👤 Orang / Keluarga', list: people },
        { key: 'couriers', label: '🛵 Kurir / Ojol', list: couriers },
        { key: 'animals', label: '🐾 Hewan Peliharaan / Liar', list: animals },
        { key: 'objects', label: '📦 Benda / Kendaraan', list: objects }
    ];

    const totalCount = categories.reduce((sum, c) => sum + c.list.length, 0);
    const header = `Terdaftar: <b>${people.length} Orang</b>, <b>${couriers.length} Kurir</b>, <b>${animals.length} Hewan</b>, <b>${objects.length} Benda</b>`;

    if (totalCount === 0) {
        datasetSummary.innerHTML = header + '<div style="margin-top:6px;color:var(--muted);font-size:12px;">Belum ada dataset terdaftar.</div>';
        return;
    }

    const accordionHtml = categories
        .filter(c => c.list.length > 0)
        .map(c => {
            const cards = c.list.map(item => {
                const thumbs = (item.images || []).map(im =>
                    `<img class="ds-hover-img" src="/datasets/${c.key}/${encodeURIComponent(item.name)}/${encodeURIComponent(im)}" ` +
                    `title="${escHtml(im)} — ${escHtml(item.name)}" ` +
                    `onerror="this.style.display='none'" onclick="openPreview(this.src)">`
                ).join('');
                const safeName = item.name.replace(/'/g, "\\'");
                const groupName = datasetGroupOf(c.key, item.name);
                const groupBadge = groupName
                    ? `<span class="mini-badge" style="cursor:default;background:rgba(139,92,246,0.18);color:#c4b5fd;border:1px solid rgba(139,92,246,0.4);">🏷️ ${escHtml(groupName)}</span>`
                    : '';
                return `<div class="dataset-target-card" data-category="${c.key}" data-name="${escHtml(item.name)}">` +
                    `<div class="target-name">${escHtml(item.name)}${groupBadge ? '<br>' + groupBadge : ''}</div>` +
                    `<div class="target-thumbs">${thumbs}</div>` +
                    `<div class="target-actions">` +
                    `<button class="btn-secondary" style="padding:2px 6px;font-size:10px;" title="Atur grup" onclick="editDatasetGroup('${c.key}','${safeName}','${groupName.replace(/'/g, "\\'")}')">Grup</button>` +
                    `<button class="btn-danger" style="padding:2px 6px;font-size:10px;" onclick="deleteDatasetTarget('${c.key}','${safeName}')">Hapus</button>` +
                    `</div>` +
                    `</div>`;
            }).join('');

            return `<details class="dataset-cat">` +
                `<summary>${c.label} <span style="color:var(--muted);font-weight:400;">(${c.list.length})</span></summary>` +
                `<div class="accordion-body">${cards}</div>` +
                `</details>`;
        })
        .join('');

    datasetSummary.innerHTML = header + `<div class="dataset-accordion">${accordionHtml}</div>`;
    attachDatasetHoverIdentify();
}

// ===== Hover auto-detect wajah pada gambar dataset (kategori Orang) =====
const dsHoverTip = (() => {
    const el = document.createElement('div');
    el.id = 'dsHoverTip';
    el.style.cssText = 'position:fixed;z-index:99999;display:none;pointer-events:none;' +
        'background:rgba(15,23,42,0.95);color:#e2e8f0;border:1px solid #38bdf8;border-radius:6px;' +
        'padding:6px 10px;font-size:12px;font-weight:600;box-shadow:0 4px 16px rgba(0,0,0,0.5);max-width:260px;';
    document.body.appendChild(el);
    return el;
})();
const dsHoverCache = new Map(); // src -> Promise<dets[]> (deteksi wajah di-cache per gambar)
let dsHoverSeq = 0;

function getDatasetImageFaceDets(src, cacheKey) {
    const key = cacheKey || src;
    if (dsHoverCache.has(key)) return dsHoverCache.get(key);
    const promise = (async () => {
        const img = await loadUrlToImage(src);
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth || img.width;
        canvas.height = img.naturalHeight || img.height;
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        const faceEngine = await getIsolatedFaceEngine();
        const dets = await faceEngine.detectFacesInFrame(canvas.toDataURL('image/jpeg', 0.85));
        return { dets, canvas };
    })();
    dsHoverCache.set(key, promise);
    return promise;
}

// Deep-scan wajah berukuran kecil (orang jauh): selain deteksi full-frame,
// gambar dipecah menjadi grid tile yang saling overlap lalu tiap tile di-upscale
// agar wajah kecil memenuhi input detector. Hasil digabung & didedupe.
// HANYA untuk analisis foto (one-shot) — terlalu berat untuk video live.
async function deepScanFacesInImage(faceEngine, srcCanvas) {
    const W = srcCanvas.width, H = srcCanvas.height;
    const baseDets = await faceEngine.detectFacesInFrame(srcCanvas.toDataURL('image/jpeg', 0.85));
    const all = baseDets.map(d => ({ ...d }));
    const seen = all
        .filter(d => d.box)
        .map(d => ({ cx: d.box.x + d.box.width / 2, cy: d.box.y + d.box.height / 2, bw: d.box.width, bh: d.box.height }));

    const GRID = 3, OV = 0.22;
    const tileW = Math.ceil(W / GRID), tileH = Math.ceil(H / GRID);
    const stepX = tileW * (1 - OV), stepY = tileH * (1 - OV);
    const tileCanvas = document.createElement('canvas');
    const tctx = tileCanvas.getContext('2d');

    for (let ty = 0; ty < GRID; ty++) {
        for (let tx = 0; tx < GRID; tx++) {
            const sx = Math.min(Math.max(tx * stepX, 0), Math.max(0, W - tileW));
            const sy = Math.min(Math.max(ty * stepY, 0), Math.max(0, H - tileH));
            const tw = Math.min(tileW, W - sx), th = Math.min(tileH, H - sy);
            const scale = Math.min(3, Math.max(1, 1024 / Math.max(tw, th)));
            tileCanvas.width = Math.max(1, Math.round(tw * scale));
            tileCanvas.height = Math.max(1, Math.round(th * scale));
            tctx.imageSmoothingEnabled = true;
            tctx.imageSmoothingQuality = 'high';
            tctx.drawImage(srcCanvas, sx, sy, tw, th, 0, 0, tileCanvas.width, tileCanvas.height);

            const td = await faceEngine.detectFacesInFrame(tileCanvas.toDataURL('image/jpeg', 0.85));
            for (const d of td) {
                if (!d.box) continue;
                const bx = sx + d.box.x / scale;
                const by = sy + d.box.y / scale;
                const bw = d.box.width / scale;
                const bh = d.box.height / scale;
                const cx = bx + bw / 2, cy = by + bh / 2;
                const dup = seen.some(s =>
                    Math.abs(s.cx - cx) < Math.max(bw, s.bw) * 0.6 &&
                    Math.abs(s.cy - cy) < Math.max(bh, s.bh) * 0.6);
                if (dup) continue;
                seen.push({ cx, cy, bw, bh });
                all.push({ ...d, box: { x: bx, y: by, width: bw, height: bh } });
            }
        }
    }
    return all;
}

// Baca langsung nilai "Min. Kemiripan (1-100)" saat ini — dipakai bersama oleh
// pipeline analisis foto & hover identifikasi agar hasilnya selalu sama.
function currentFaceThreshold() {
    const raw = faceSimilarityInput ? faceSimilarityInput.value : faceSimilaritySlider ? faceSimilaritySlider.value : faceSimilarityThreshold;
    const v = parseInt(raw, 10);
    return (!isNaN(v) && v >= 1 && v <= 100) ? v : faceSimilarityThreshold;
}

async function identifyFacesInDatasetImage(src, point, cacheKey) {
    if (!faceMatcher) return { pointHit: false, names: [], box: null, dets: [] };
    const simThreshold = currentFaceThreshold();
    const { dets, canvas } = await getDatasetImageFaceDets(src, cacheKey);
    const all = Array.isArray(dets) ? dets : [];
    // Samakan dengan pipeline analisis: buang deteksi wajah terlalu kecil (<34px)
    const valid = all.filter(d => d.box && d.box.width >= 34 && d.box.height >= 34);

    // Pilih wajah yang tepat di bawah kursor (dalam koordinat gambar)
    let targetDet = null;
    if (point) {
        for (const d of valid) {
            const b = d.box;
            const pad = Math.max(b.width, b.height) * 0.15;
            if (point.x >= b.x - pad && point.x <= b.x + b.width + pad &&
                point.y >= b.y - pad && point.y <= b.y + b.height + pad) {
                targetDet = d;
                break;
            }
        }
    }
    const toCheck = targetDet ? [targetDet] : valid;
    const faceEngine = await getIsolatedFaceEngine();
    const names = [];
    for (const d of toCheck) {
        // Descriptor dengan koreksi wajah miring — sama seperti pipeline analisis,
        // supaya hasil hover konsisten dengan hasil tombol Analisis Foto.
        const desc = await descriptorWithUpright(faceEngine, canvas, d);
        const m = faceMatcher.findBestMatch(new Float32Array(desc));
        if (m && m.label !== 'unknown') {
            const sim = distanceToSimilarityPct(m.distance);
            if (sim >= simThreshold) {
                names.push(`${m.label} (${sim}%)${isLiveSearchTarget(m.label) ? '' : ' ·NT'}`);
            }
        }
    }
    return { pointHit: !!targetDet, names: [...new Set(names)], box: targetDet ? targetDet.box : null, dets: valid };
}

function attachDatasetHoverIdentify() {
    if (!datasetSummary) return;
    datasetSummary.querySelectorAll('.dataset-target-card').forEach(card => {
        if (card.dataset.category !== 'people') return;
        card.querySelectorAll('img.ds-hover-img').forEach(img => {
            const imgPoint = (ev) => {
                const rect = img.getBoundingClientRect();
                const w = img.naturalWidth || img.width || rect.width;
                const h = img.naturalHeight || img.height || rect.height;
                if (!w || !h) return null;
                return {
                    x: (ev.clientX - rect.left) * (w / rect.width),
                    y: (ev.clientY - rect.top) * (h / rect.height)
                };
            };
            img.addEventListener('mouseenter', (e) => {
                const seq = ++dsHoverSeq;
                img._dsHoverPoint = imgPoint(e);
                dsHoverTip.style.display = 'block';
                dsHoverTip.innerText = '🔍 Mengenali wajah...';
                const move = (ev) => {
                    img._dsHoverPoint = imgPoint(ev);
                    dsHoverTip.style.left = Math.min(window.innerWidth - 280, ev.clientX + 14) + 'px';
                    dsHoverTip.style.top = (ev.clientY + 14) + 'px';
                };
                move(e);
                img._dsHoverMove = move;
                identifyFacesInDatasetImage(img.src, img._dsHoverPoint)
                    .then(res => {
                        if (seq !== dsHoverSeq || !img.matches(':hover')) return;
                        if (res.pointHit) {
                            dsHoverTip.innerText = res.names.length
                                ? '👤 ' + res.names.join(', ')
                                : '❓ Wajah tidak dikenali / di bawah threshold';
                        } else {
                            dsHoverTip.innerText = '🖱️ Arahkan kursor tepat di wajah untuk identifikasi';
                        }
                    })
                    .catch(() => {
                        if (seq === dsHoverSeq) dsHoverTip.innerText = '⚠️ Gagal mengenali wajah';
                    });
            });
            img.addEventListener('mousemove', (e) => {
                if (img._dsHoverMove) img._dsHoverMove(e);
            });
            img.addEventListener('mouseleave', () => {
                dsHoverSeq++;
                dsHoverTip.style.display = 'none';
            });
        });
    });
}

// ===== Hover auto-detect wajah pada hasil analisis foto (gambar kotak deteksi) =====
const analysisOverlay = document.getElementById('imageAnalysisOverlay');
const ANALYSIS_HOVER_CACHE_KEY = 'analysis-result';

function sizeAnalysisOverlay() {
    if (!analysisOverlay || !imageAnalysisImg) return;
    const w = imageAnalysisImg.clientWidth;
    const h = imageAnalysisImg.clientHeight;
    if (w > 0 && h > 0) {
        analysisOverlay.width = w;
        analysisOverlay.height = h;
    }
}

function clearAnalysisOverlay() {
    if (analysisOverlay && analysisOverlay.width) {
        analysisOverlay.getContext('2d').clearRect(0, 0, analysisOverlay.width, analysisOverlay.height);
    }
}

// Gambar semua kotak wajah yang terdeteksi; wajah di bawah kursor diberi warna
// mencolok + label nama. Koordinat box dalam pixel gambar asli → diskalakan ke tampilan.
function drawAnalysisDetections(dets, hoverBox, label) {
    if (!analysisOverlay) return;
    sizeAnalysisOverlay();
    const ctx = analysisOverlay.getContext('2d');
    ctx.clearRect(0, 0, analysisOverlay.width, analysisOverlay.height);
    const iw = imageAnalysisImg.naturalWidth || imageAnalysisImg.width;
    const ih = imageAnalysisImg.naturalHeight || imageAnalysisImg.height;
    if (!iw || !ih) return;
    const sx = analysisOverlay.width / iw;
    const sy = analysisOverlay.height / ih;

    (dets || []).forEach(d => {
        const b = d.box;
        if (!b) return;
        const isHover = hoverBox && b === hoverBox;
        const x = b.x * sx, y = b.y * sy, w = b.width * sx, h = b.height * sy;
        ctx.strokeStyle = isHover ? '#38bdf8' : 'rgba(148,163,184,0.75)';
        ctx.lineWidth = isHover ? 3.5 : 1.5;
        ctx.strokeRect(x, y, w, h);
        if (isHover && label) {
            ctx.font = 'bold 13px sans-serif';
            const tw = ctx.measureText(label).width + 12;
            const ly = Math.max(2, y - 20);
            ctx.fillStyle = 'rgba(2,6,23,0.92)';
            ctx.fillRect(x, ly, tw, 20);
            ctx.fillStyle = '#e2e8f0';
            ctx.fillText(label, x + 6, ly + 14);
        }
    });
}

function attachAnalysisImageHoverIdentify() {
    if (!imageAnalysisImg || !analysisOverlay || imageAnalysisImg.dataset.hoverBound) return;
    imageAnalysisImg.dataset.hoverBound = '1';

    imageAnalysisImg.addEventListener('load', sizeAnalysisOverlay);
    window.addEventListener('resize', () => {
        if (imageAnalysisBox && imageAnalysisBox.style.display !== 'none') sizeAnalysisOverlay();
    });

    const imgPoint = (ev) => {
        const rect = imageAnalysisImg.getBoundingClientRect();
        const w = imageAnalysisImg.naturalWidth || imageAnalysisImg.width || rect.width;
        const h = imageAnalysisImg.naturalHeight || imageAnalysisImg.height || rect.height;
        if (!w || !h) return null;
        return {
            x: (ev.clientX - rect.left) * (w / rect.width),
            y: (ev.clientY - rect.top) * (h / rect.height)
        };
    };

    let hoverTimer = null;
    const identifyAt = (point) => {
        const seq = ++dsHoverSeq;
        identifyFacesInDatasetImage(imageAnalysisImg.src, point, ANALYSIS_HOVER_CACHE_KEY)
            .then(res => {
                if (seq !== dsHoverSeq || !imageAnalysisImg.matches(':hover')) return;
                const label = res.names.length ? res.names.join(', ') : null;
                drawAnalysisDetections(res.dets, res.pointHit ? res.box : null, label ? '👤 ' + label : null);
                if (res.pointHit) {
                    dsHoverTip.innerText = label
                        ? '👤 ' + label
                        : '❓ Wajah tidak dikenali / di bawah threshold';
                } else {
                    dsHoverTip.innerText = '🖱️ Arahkan kursor tepat di wajah untuk identifikasi';
                }
            })
            .catch(() => {
                if (seq === dsHoverSeq) dsHoverTip.innerText = '⚠️ Gagal mengenali wajah';
            });
    };

    imageAnalysisImg.addEventListener('mouseenter', (e) => {
        dsHoverTip.style.display = 'block';
        dsHoverTip.innerText = '🔍 Mengenali wajah...';
        const move = (ev) => {
            dsHoverTip.style.left = Math.min(window.innerWidth - 280, ev.clientX + 14) + 'px';
            dsHoverTip.style.top = (ev.clientY + 14) + 'px';
        };
        move(e);
        imageAnalysisImg._dsHoverMove = move;
        identifyAt(imgPoint(e));
    });
    imageAnalysisImg.addEventListener('mousemove', (e) => {
        if (imageAnalysisImg._dsHoverMove) imageAnalysisImg._dsHoverMove(e);
        clearTimeout(hoverTimer);
        hoverTimer = setTimeout(() => identifyAt(imgPoint(e)), 180);
    });
    imageAnalysisImg.addEventListener('mouseleave', () => {
        dsHoverSeq++;
        clearTimeout(hoverTimer);
        dsHoverTip.style.display = 'none';
        clearAnalysisOverlay();
    });
}

async function loadDatasets(showTaskBar = true) {
    if (showTaskBar) showTaskProgress('Memuat dataset & vektor AI...');
    const [dsRes, vecRes] = await Promise.all([
        fetch('/api/datasets'),
        fetch('/api/vectors').catch(() => null),
        loadDatasetGroups()
    ]);

    const { basePath, vectorsFile, people, couriers, animals, objects } = await dsRes.json();
    if (basePath) datasetBaseDir = basePath;
    if (vectorsFile) vectorsCachePath = vectorsFile;
    updateTargetFolderPreview();

    const serverVectors = (vecRes && vecRes.ok) ? await vecRes.json() : {};
    const newlyComputedVectors = {};
    searchTargetSelect.innerHTML = '<option value="">-- Pilih Target dari Dataset --</option>';

    const faceDescriptors = [];
    for (const p of people) {
        const opt = document.createElement('option');
        opt.value = `people|${p.name}`;
        opt.innerText = `[Orang] ${p.name}`;
        searchTargetSelect.appendChild(opt);

        const descs = [];
        for (const imgName of p.images) {
            const key = faceVectorKey(`people/${p.name}/${imgName}`);
            let descriptor = serverVectors[key] ? new Float32Array(serverVectors[key]) : null;
            if (!descriptor) {
                await yieldUI();
                try {
                    const img = await loadUrlToImage(`/datasets/people/${encodeURIComponent(p.name)}/${encodeURIComponent(imgName)}`);
                    const audit = await auditPhotoForDataset(img, imgName, 'people');
                    if (audit.passed && audit.vector) {
                        descriptor = new Float32Array(audit.vector);
                        newlyComputedVectors[key] = audit.vector;
                        renderAuditReportItem(audit);
                    } else {
                        const delBtn = `<button class="btn-danger" style="padding:2px 7px;font-size:10px;" onclick="deleteSingleDatasetFile('people','${p.name.replace(/'/g, "\\'")}','${imgName.replace(/'/g, "\\'")}')">Hapus File</button>`;
                        renderAuditReportItem(audit, delBtn);
                    }
                } catch (e) {}
            }
            if (descriptor) descs.push(descriptor);
        }
        if (descs.length > 0) faceDescriptors.push(new faceapi.LabeledFaceDescriptors(p.name, descs));
    }
    faceMatcher = buildFaceMatcher(faceDescriptors);

    const loadMobilenetCategory = async (list, catName, labelPrefix, targetArr) => {
        targetArr.length = 0;
        for (const item of list) {
            const opt = document.createElement('option');
            opt.value = `${catName}|${item.name}`;
            opt.innerText = `[${labelPrefix}] ${item.name}`;
            searchTargetSelect.appendChild(opt);

            const embs = [];
            for (const imgName of item.images) {
                const key = `${catName}/${item.name}/${imgName}`;
                let emb = serverVectors[key] ? new Float32Array(serverVectors[key]) : null;
                if (!emb) {
                    await yieldUI();
                    try {
                        const img = await loadUrlToImage(`/datasets/${catName}/${encodeURIComponent(item.name)}/${encodeURIComponent(imgName)}`);
                        emb = extractEmbedding(prepareNormalizedCanvas(img, 224));
                        newlyComputedVectors[key] = Array.from(emb);
                    } catch (e) {}
                }
                if (emb) embs.push(emb);
            }
            if (embs.length > 0) targetArr.push({ name: item.name, embeddings: embs });
        }
    };

    await loadMobilenetCategory(couriers, 'couriers', 'Kurir/Ojol', courierDataset);
    await loadMobilenetCategory(animals, 'animals', 'Hewan', animalDataset);
    await loadMobilenetCategory(objects, 'objects', 'Benda', objectDataset);

    if (Object.keys(newlyComputedVectors).length > 0) {
        await fetch('/api/vectors', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ vectors: newlyComputedVectors })
        }).catch(() => {});
    }
    applySearchTargetFilter();
    renderDatasetSummary(people, couriers, animals, objects);
    renderLiveSearchTargets(people);

    peopleNamesDatalist.innerHTML = '';
    people.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p.name;
        peopleNamesDatalist.appendChild(opt);
    });
    if (showTaskBar) hideTaskProgress();
}

// ==========================================
// 7. MANAJEMEN PROFIL KAMERA, RTSP & WATCHDOG
// ==========================================
async function loadCamerasList() {
    try {
        const res = await fetch('/api/cameras');
        camerasState = await res.json();
        savedCameraSelect.innerHTML = '<option value="">-- Kamera / Channel Tersimpan --</option>';
        camerasState.cameras.forEach(cam => {
            const opt = document.createElement('option');
            opt.value = cam.id;
            opt.innerText = `${cam.id === camerasState.autoConnectId ? '⭐ ' : ''}${cam.name}`;
            savedCameraSelect.appendChild(opt);
        });
    } catch (e) {}
}

savedCameraSelect.addEventListener('change', () => {
    const cam = camerasState.cameras.find(c => c.id === savedCameraSelect.value);
    if (!cam) return;
    cameraNameInput.value = cam.name;
    cctvUrlInput.value = cam.rtspUrl;
    syncDvrFieldsFromRtspUrl(cam.rtspUrl);
    cameraAutoConnectCheck.checked = (cam.id === camerasState.autoConnectId);
    connectRtspCamera(cam.rtspUrl, cam.name);
});

saveCameraBtn.addEventListener('click', async () => {
    const name = cameraNameInput.value.trim();
    const rtspUrl = cctvUrlInput.value.trim();
    if (!name || !rtspUrl) return alert('Isi Nama Kamera/Channel dan URL RTSP terlebih dahulu.');

    const res = await fetch('/api/cameras', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            id: savedCameraSelect.value || undefined,
            name,
            rtspUrl,
            autoConnect: cameraAutoConnectCheck.checked
        })
    });
    const data = await res.json();
    if (res.ok) {
        await loadCamerasList();
        if (data.camera) savedCameraSelect.value = data.camera.id;
        alert(data.message);
    } else {
        alert(data.error);
    }
});

deleteCameraBtn.addEventListener('click', async () => {
    const camId = savedCameraSelect.value;
    if (!camId) return alert('Pilih kamera/channel tersimpan yang ingin dihapus.');
    if (!confirm('Hapus profil kamera ini?')) return;
    await fetch(`/api/cameras/${encodeURIComponent(camId)}`, { method: 'DELETE' });
    cameraNameInput.value = '';
    cctvUrlInput.value = '';
    cameraAutoConnectCheck.checked = false;
    await loadCamerasList();
});

tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        tabBtns.forEach(b => b.classList.remove('active'));
        panels.forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(btn.dataset.tab).classList.add('active');
    });
});

function setSourceStatus(text, isError = false) {
    if (!text) {
        sourceLoadStatus.style.display = 'none';
        sourceLoadStatus.innerText = '';
        return;
    }
    sourceLoadStatus.style.display = 'block';
    sourceLoadStatus.style.color = isError ? 'var(--danger)' : 'var(--accent)';
    sourceLoadStatus.innerText = text;
}

function stopAllSources(isManual = true) {
    if (isManual) {
        userManuallyStopped = true;
        activeRtspConnection = null;
    }
    if (hlsPlayer) { hlsPlayer.destroy(); hlsPlayer = null; }
    if (activeStream) { activeStream.getTracks().forEach(t => t.stop()); activeStream = null; }
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    try { video.load(); } catch (e) {}
    fetch('/api/cctv/stop', { method: 'POST' }).catch(() => {});

    connectCctvBtn.style.display = 'inline-block';
    stopCctvBtn.style.display = 'none';
    startShareBtn.style.display = 'inline-block';
    stopShareBtn.style.display = 'none';
    loadYoutubeBtn.style.display = 'inline-block';
    stopYoutubeBtn.style.display = 'none';
    analyzePhotoBtn.style.display = 'inline-block';
    stopPhotoBtn.style.display = 'none';
    startWebcamBtn.style.display = 'inline-block';
    stopWebcamBtn.style.display = 'none';
    imageSourceAnalyzed = false;
    hideTaskProgress();
    if (imageAnalysisBox) imageAnalysisBox.style.display = 'none';
    setSourceStatus('');
}

async function connectRtspCamera(url, camName = 'CCTV / DVR') {
    stopAllSources(false);
    userManuallyStopped = false;
    activeRtspConnection = { rtspUrl: url, cameraName: camName };
    lastVideoTimeSeen = -1;
    stalledTickCount = 0;

    connectCctvBtn.disabled = true;
    connectCctvBtn.innerText = 'Menghubungkan...';
    setSourceStatus(`⏳ Menghubungkan ke ${camName}...`);
    showTaskProgress(`Menghubungkan ke ${camName} (menunggu stream HLS)...`);

    try {
        let playUrl = url;
        if (url.startsWith('rtsp://')) {
            const res = await fetch('/api/cctv/start', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ rtspUrl: url, cameraName: camName })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error);
            playUrl = data.streamUrl;
        }

        currentSourceType = 'cctv';
        currentSourceLabel = camName;

        if (typeof Hls !== 'undefined' && Hls.isSupported() && playUrl.includes('.m3u8')) {
            hlsPlayer = new Hls({ lowLatencyMode: true });
            hlsPlayer.loadSource(playUrl);
            hlsPlayer.attachMedia(video);
            hlsPlayer.on(Hls.Events.MANIFEST_PARSED, () => video.play());
            hlsPlayer.on(Hls.Events.ERROR, (ev, errData) => {
                if (errData.fatal && !userManuallyStopped && activeRtspConnection) {
                    setSourceStatus('⚠️ Koneksi HLS terputus, Watchdog menyambung ulang...', true);
                    setTimeout(() => {
                        if (!userManuallyStopped && activeRtspConnection) {
                            connectRtspCamera(activeRtspConnection.rtspUrl, activeRtspConnection.cameraName);
                        }
                    }, 3000);
                }
            });
        } else {
            video.src = playUrl;
            video.play();
        }

        connectCctvBtn.style.display = 'none';
        stopCctvBtn.style.display = 'inline-block';
        hideTaskProgress();
        setSourceStatus(`🟢 Terhubung: ${camName} (Watchdog Auto-Reconnect Aktif)`);
    } catch (err) {
        hideTaskProgress();
        setSourceStatus(`❌ ${err.message}`, true);
    } finally {
        connectCctvBtn.disabled = false;
        connectCctvBtn.innerText = 'Hubungkan CCTV / DVR';
    }
}

connectCctvBtn.addEventListener('click', () => {
    const url = cctvUrlInput.value.trim();
    if (!url) return alert('Pilih merek DVR & channel atau masukkan URL RTSP terlebih dahulu.');
    const camName = cameraNameInput.value.trim() || 'CCTV / DVR';
    connectRtspCamera(url, camName);
});
stopCctvBtn.addEventListener('click', () => { stopAllSources(true); video.pause(); });

startShareBtn.addEventListener('click', async () => {
    stopAllSources(true);
    try {
        activeStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
        currentSourceType = 'share';
        currentSourceLabel = 'Screen Share CCTV/DVR';
        video.srcObject = activeStream;
        video.play();
        startShareBtn.style.display = 'none';
        stopShareBtn.style.display = 'inline-block';
    } catch (err) {
        alert('Share layar dibatalkan: ' + err.message);
    }
});
stopShareBtn.addEventListener('click', () => { stopAllSources(true); video.pause(); });

loadYoutubeBtn.addEventListener('click', async () => {
    const ytUrl = youtubeUrlInput.value.trim();
    if (!ytUrl) return alert('Masukkan link video YouTube terlebih dahulu.');

    stopAllSources(true);
    loadYoutubeBtn.disabled = true;
    loadYoutubeBtn.innerText = 'Memuat YouTube...';
    setSourceStatus('⏳ Menghubungi YouTube & menyiapkan stream video...');
    showTaskProgress('Menghubungi YouTube & menyiapkan stream (langsung play atau fallback download)...');

    try {
        const res = await fetch('/api/youtube', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: ytUrl })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Gagal memuat video YouTube.');

        if (data.isLive && data.streamUrl) {
            currentSourceType = 'youtube_live';
            currentSourceLabel = `YouTube Live: ${data.title || 'Stream'}`;
            if (typeof Hls !== 'undefined' && Hls.isSupported()) {
                hlsPlayer = new Hls({ lowLatencyMode: true });
                hlsPlayer.loadSource(data.streamUrl);
                hlsPlayer.attachMedia(video);
                hlsPlayer.on(Hls.Events.MANIFEST_PARSED, () => video.play());
                hlsPlayer.on(Hls.Events.ERROR, (ev, errData) => {
                    if (!errData.fatal || userManuallyStopped) return;
                    setSourceStatus('⚠️ Stream YouTube Live terputus, mencoba pulih...', true);
                    if (errData.type === Hls.ErrorTypes.NETWORK_ERROR) {
                        setTimeout(() => { if (hlsPlayer) hlsPlayer.startLoad(); }, 2000);
                    } else if (errData.type === Hls.ErrorTypes.MEDIA_ERROR) {
                        setTimeout(() => { if (hlsPlayer) hlsPlayer.recoverMediaError(); }, 2000);
                    } else {
                        setSourceStatus('❌ Stream YouTube Live berhenti.', true);
                    }
                });
            } else {
                video.src = data.streamUrl;
                video.play();
            }
            setSourceStatus(`🔴 Live aktif: ${data.title}`);
        } else if (data.hlsUrl) {
            // Video YouTube non-live yang di-stream via HLS on-the-fly (tanpa download penuh)
            currentSourceType = 'file';
            currentSourceLabel = `YouTube Stream: ${data.title || 'Video'}`;
            if (typeof Hls !== 'undefined' && Hls.isSupported()) {
                hlsPlayer = new Hls();
                hlsPlayer.loadSource(data.hlsUrl);
                hlsPlayer.attachMedia(video);
                hlsPlayer.on(Hls.Events.MANIFEST_PARSED, () => video.play());
                hlsPlayer.on(Hls.Events.ERROR, (ev, errData) => {
                    if (!errData.fatal || userManuallyStopped) return;
                    setSourceStatus('⚠️ Stream YouTube terputus, mencoba pulih...', true);
                    if (errData.type === Hls.ErrorTypes.NETWORK_ERROR) {
                        setTimeout(() => { if (hlsPlayer) hlsPlayer.startLoad(); }, 2000);
                    } else if (errData.type === Hls.ErrorTypes.MEDIA_ERROR) {
                        setTimeout(() => { if (hlsPlayer) hlsPlayer.recoverMediaError(); }, 2000);
                    }
                });
            } else {
                video.src = data.hlsUrl;
                video.play();
            }
            setSourceStatus(`▶️ Memutar YouTube (streaming): ${data.title}`);
        } else {
            currentSourceType = 'file';
            currentSourceLabel = `YouTube: ${data.title || 'Video'}`;
            video.src = data.videoUrl;
            await video.play();
            setSourceStatus(`▶️ Memutar YouTube: ${data.title}`);
        }

        loadYoutubeBtn.style.display = 'none';
        stopYoutubeBtn.style.display = 'inline-block';
        hideTaskProgress();
    } catch (err) {
        hideTaskProgress();
        setSourceStatus(`❌ ${err.message}`, true);
        alert(err.message);
    } finally {
        loadYoutubeBtn.disabled = false;
        loadYoutubeBtn.innerText = 'Muat Video YouTube';
    }
});
stopYoutubeBtn.addEventListener('click', () => { stopAllSources(true); video.pause(); });

uploadVideoBtn.addEventListener('click', async () => {
    const file = videoFileInput.files[0];
    if (!file) return alert('Pilih file video terlebih dahulu.');
    stopAllSources(true);
    showTaskProgress(`Mengunggah video ${file.name}...`);
    try {
        const formData = new FormData();
        formData.append('video', file);
        const res = await fetch('/api/upload-video', { method: 'POST', body: formData });
        const data = await res.json();
        hideTaskProgress();
        if (res.ok) {
            currentSourceType = 'file';
            currentSourceLabel = `Video: ${data.videoName}`;
            video.src = data.videoUrl;
            video.play();
        } else {
            alert(data.error || 'Gagal mengunggah video.');
        }
    } catch (err) {
        hideTaskProgress();
        alert('Gagal mengunggah video: ' + err.message);
    }
});

analyzePhotoBtn.addEventListener('click', async () => {
    const file = photoFileInput.files[0];
    if (!file) return alert('Pilih file gambar (JPG/PNG) terlebih dahulu.');

    stopAllSources(true);
    analyzePhotoBtn.disabled = true;
    analyzePhotoBtn.innerText = 'Menganalisis...';
    setSourceStatus(`⏳ Menganalisis foto ${file.name}...`);
    showTaskProgress('Menganalisis wajah & objek dalam foto...');

    try {
        let img;
        try {
            const prep = await prepareDatasetImage(file);
            img = prep.img;
        } catch (e) {
            throw new Error(`Gagal memuat gambar: ${e.message}`);
        }

        // Upscale foto beresolusi rendah agar wajah kecil tetap terdeteksi.
        // Tanpa ini, face detector membuang wajah <34px dan COCO-SSD melewatkan
        // objek kecil — foto hasil resize tetap dianalisis dalam 1 pass penuh.
        const MIN_ANALYSIS_DIM = 960;
        const MAX_UPSCALE = 6;
        const srcW = img.width || img.naturalWidth;
        const srcH = img.height || img.naturalHeight;
        const maxDim = Math.max(srcW, srcH);
        const upScale = maxDim < MIN_ANALYSIS_DIM
            ? Math.min(MIN_ANALYSIS_DIM / maxDim, MAX_UPSCALE)
            : 1;
        const outW = Math.max(1, Math.round(srcW * upScale));
        const outH = Math.max(1, Math.round(srcH * upScale));

        const photoCanvas = document.createElement('canvas');
        photoCanvas.width = outW;
        photoCanvas.height = outH;
        const pctx = photoCanvas.getContext('2d');
        // imageSmoothingQuality tinggi agar upscale tidak terlalu blur
        pctx.imageSmoothingEnabled = true;
        pctx.imageSmoothingQuality = 'high';
        pctx.drawImage(img, 0, 0, outW, outH);

        const stream = photoCanvas.captureStream(1);
        activeStream = stream;
        currentSourceType = 'image';
        currentSourceLabel = `Foto: ${file.name}`;
        imageSourceAnalyzed = false;
        Object.keys(frameStreakMap).forEach(k => { frameStreakMap[k] = 0; });

        video.srcObject = stream;
        await video.play();

        analyzePhotoBtn.style.display = 'none';
        stopPhotoBtn.style.display = 'inline-block';
        setSourceStatus(`🖼️ Foto dimuat: ${file.name} — AI menganalisis sekali jalan`);

        // Inferensi AI berjalan di tick berikutnya — tahan progress sampai selesai
        if (photoAnalysisResolve) { const stale = photoAnalysisResolve; photoAnalysisResolve = null; stale(); }
        const analysisDone = new Promise(res => { photoAnalysisResolve = res; });
        const safetyTimeout = new Promise(res => setTimeout(res, 90000));
        startPhotoAnalysisAnimation();
        await Promise.race([analysisDone, safetyTimeout]);
        await finishPhotoAnalysisAnimation();
    } catch (err) {
        stopPhotoAnalysisAnimation();
        hideTaskProgress();
        setSourceStatus(`❌ Gagal memuat gambar: ${err.message}`, true);
    } finally {
        stopPhotoAnalysisAnimation();
        hideTaskProgress();
        analyzePhotoBtn.disabled = false;
        analyzePhotoBtn.innerText = '🔍 Analisis Foto';
    }
});
stopPhotoBtn.addEventListener('click', () => { stopAllSources(true); video.pause(); });

startWebcamBtn.addEventListener('click', async () => {
    stopAllSources(true);
    try {
        activeStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        currentSourceType = 'webcam';
        currentSourceLabel = 'Webcam';
        video.srcObject = activeStream;
        video.play();
        startWebcamBtn.style.display = 'none';
        stopWebcamBtn.style.display = 'inline-block';
    } catch (err) {
        alert('Gagal mengakses webcam: ' + err.message);
    }
});
stopWebcamBtn.addEventListener('click', () => { stopAllSources(true); video.pause(); });

// ==========================================
// 8. ANALISIS SERAGAM KURIR & PENGENALAN WAJAH
// ==========================================
const cropCanvas = document.createElement('canvas');
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

function detectCourierByUniformColor(torsoCanvas) {
    const w = torsoCanvas.width;
    const h = torsoCanvas.height;
    if (w < 15 || h < 15) return null;

    const imgData = cropCtx.getImageData(0, 0, w, h).data;
    let greenPixels = 0, orangePixels = 0, redPixels = 0, total = 0;

    for (let i = 0; i < imgData.length; i += 16) {
        const r = imgData[i], g = imgData[i + 1], b = imgData[i + 2];
        total++;
        if (g > 110 && g > r * 1.25 && g > b * 1.25) greenPixels++;
        else if (r > 180 && g > 65 && g < 145 && b < 60) orangePixels++;
        else if (r > 165 && g < 65 && b < 65) redPixels++;
    }

    if (total === 0) return null;
    if (orangePixels / total > 0.22) return 'Kurir Shopee Express (SPX)';
    if (greenPixels / total > 0.22) return 'Ojol (Gojek / Grab)';
    if (redPixels / total > 0.25) return 'Kurir (J&T / JNE)';
    return null;
}

const headCropCanvas = document.createElement('canvas');
const headCropCtx = headCropCanvas.getContext('2d');
const frameSnapCanvas = document.createElement('canvas');
const frameSnapCtx = frameSnapCanvas.getContext('2d');

// ===== Wajah miring: hitung sudut garis mata & descriptor dari crop yang di-rotate tegak =====
function eyeLineAngleRad(landmarks) {
    if (!landmarks || !landmarks.leftEye || !landmarks.rightEye) return 0;
    return Math.atan2(
        landmarks.rightEye.y - landmarks.leftEye.y,
        landmarks.rightEye.x - landmarks.leftEye.x
    );
}

function derotateFaceRegion(srcCanvas, box, angleRad) {
    const size = Math.ceil(Math.max(box.width, box.height) * 1.7);
    const cx = box.x + box.width / 2;
    const cy = box.y + box.height / 2;
    const c = document.createElement('canvas');
    c.width = size;
    c.height = size;
    const cctx = c.getContext('2d');
    cctx.translate(size / 2, size / 2);
    cctx.rotate(-angleRad);
    cctx.drawImage(srcCanvas, cx - size / 2, cy - size / 2, size, size, -size / 2, -size / 2, size, size);
    return c;
}

// Ambil region wajah (derotate bila miring, atau crop ber-margin), lalu
// upscale ke ~256px — descriptor dari wajah kecil jadi dihitung dari resolusi
// lebih besar sehingga kemiripan tidak lagi jatuh di bawah threshold.
function faceRegionCanvas(srcCanvas, det, angleRad) {
    const box = det.box;
    if (Math.abs(angleRad) >= 0.14) return derotateFaceRegion(srcCanvas, box, angleRad);
    const size = Math.ceil(Math.max(box.width, box.height) * 2.2);
    const cx = box.x + box.width / 2;
    const cy = box.y + box.height / 2;
    const region = document.createElement('canvas');
    region.width = 256;
    region.height = 256;
    const rctx = region.getContext('2d');
    rctx.imageSmoothingEnabled = true;
    rctx.imageSmoothingQuality = 'high';
    rctx.drawImage(srcCanvas, cx - size / 2, cy - size / 2, size, size, 0, 0, 256, 256);
    return region;
}

function upscaleRegionTo(region, target) {
    if (region.width >= target) return region;
    const c = document.createElement('canvas');
    c.width = target; c.height = target;
    const cctx = c.getContext('2d');
    cctx.imageSmoothingEnabled = true;
    cctx.imageSmoothingQuality = 'high';
    cctx.drawImage(region, 0, 0, target, target);
    return c;
}

// Return descriptor terbaik: descriptor asli, atau descriptor yang dihitung
// ulang dari crop wajah yang sudah tegak & ter-upscale bila wajah miring
// (>~8°) atau kecil (<96px) — penyebab umum kemiripan jatuh di bawah threshold.
async function descriptorWithUpright(faceEngine, srcCanvas, det) {
    const ang = eyeLineAngleRad(det.landmarks);
    const boxSize = Math.max(det.box.width, det.box.height);
    if (Math.abs(ang) < 0.14 && boxSize >= 96) return det.descriptor;
    try {
        let region = faceRegionCanvas(srcCanvas, det, ang);
        region = upscaleRegionTo(region, 256);
        const res = await faceEngine.getSingleFaceDescriptor(region.toDataURL('image/jpeg', 0.92));
        return res ? res.descriptor : det.descriptor;
    } catch (e) {
        return det.descriptor;
    }
}

async function recognizeFaceFromPersonBox(mediaEl, mediaW, mediaH, personBox, faceEngine) {
    if (!faceMatcher) return { matched: null, bestSimilarity: null };
    const [rx, ry, rw, rh] = personBox;

    const padX = rw * 0.14;
    const padTop = rh * 0.10;
    const cropX = Math.max(0, Math.floor(rx - padX));
    const cropY = Math.max(0, Math.floor(ry - padTop));
    const cropW = Math.min(mediaW - cropX, Math.ceil(rw + padX * 2));
    const cropH = Math.min(mediaH - cropY, Math.ceil(rh * 0.72 + padTop));

    if (cropW < 30 || cropH < 30) return { matched: null, bestSimilarity: null };

    const maxSide = Math.max(cropW, cropH);
    const upScale = maxSide < 288 ? (288 / maxSide) : 1;
    const scaledW = Math.round(cropW * upScale);
    const scaledH = Math.round(cropH * upScale);
    const borderPad = Math.round(Math.max(scaledW, scaledH) * 0.12);

    headCropCanvas.width = scaledW + borderPad * 2;
    headCropCanvas.height = scaledH + borderPad * 2;
    headCropCtx.fillStyle = '#808080';
    headCropCtx.fillRect(0, 0, headCropCanvas.width, headCropCanvas.height);
    headCropCtx.imageSmoothingEnabled = true;
    headCropCtx.filter = 'contrast(1.25) brightness(1.08) saturate(0.85)';
    headCropCtx.drawImage(mediaEl, cropX, cropY, cropW, cropH, borderPad, borderPad, scaledW, scaledH);
    headCropCtx.filter = 'none';

    const dets = await faceEngine.detectFacesInCrop(headCropCanvas.toDataURL('image/jpeg', 0.90));
    let bestCandidate = null;
    let highestSimilarity = -1;
    let bestFaceBox = null;
    let bestFaceArea = -1;

    for (const det of dets) {
        const origFaceX = cropX + ((det.box.x - borderPad) / upScale);
        const origFaceY = cropY + ((det.box.y - borderPad) / upScale);
        const origFaceW = det.box.width / upScale;
        const origFaceH = det.box.height / upScale;

        if (origFaceW < 34 || origFaceH < 34) continue;

        const faceCenterX = origFaceX + origFaceW / 2;
        const faceCenterY = origFaceY + origFaceH / 2;
        if (
            faceCenterX < rx || faceCenterX > (rx + rw) ||
            faceCenterY < (ry - rh * 0.08) || faceCenterY > (ry + rh * 0.65)
        ) {
            continue;
        }

        // Simpan kotak wajah terbesar di area kepala — dipakai untuk
        // melingkari wajah walau tidak cocok dengan dataset (orang tak dikenal)
        const area = origFaceW * origFaceH;
        if (area > bestFaceArea) {
            bestFaceArea = area;
            bestFaceBox = { x: origFaceX, y: origFaceY, w: origFaceW, h: origFaceH };
        }

        const desc = await descriptorWithUpright(faceEngine, headCropCanvas, det);
        const match = faceMatcher.findBestMatch(new Float32Array(desc));
        if (match.label === 'unknown') continue;

        const similarity = distanceToSimilarityPct(match.distance);
        if (similarity > highestSimilarity) {
            highestSimilarity = similarity;
            bestCandidate = {
                name: match.label,
                similarity,
                conf: `${similarity}%`,
                videoBox: { x: origFaceX, y: origFaceY, w: origFaceW, h: origFaceH }
            };
        }
    }

    if (!bestCandidate) return { matched: null, bestSimilarity: null, faceBox: bestFaceBox };
    if (bestCandidate.similarity >= faceSimilarityThreshold) {
        return { matched: bestCandidate, bestSimilarity: bestCandidate.similarity, faceBox: bestCandidate.videoBox };
    }
    return { matched: null, bestSimilarity: bestCandidate.similarity, faceBox: bestFaceBox };
}

function getIntrusionZoneRect(width, height) {
    const pos = zonePositionSelect.value;
    if (pos === 'custom') {
        return {
            x: customZoneNorm.x * width,
            y: customZoneNorm.y * height,
            w: customZoneNorm.w * width,
            h: customZoneNorm.h * height
        };
    }
    if (pos === 'full') return { x: 10, y: 10, w: width - 20, h: height - 20 };
    if (pos === 'bottom') return { x: width * 0.1, y: height * 0.5, w: width * 0.8, h: height * 0.45 };
    if (pos === 'left') return { x: 10, y: height * 0.15, w: width * 0.45, h: height * 0.75 };
    if (pos === 'right') return { x: width * 0.52, y: height * 0.15, w: width * 0.45, h: height * 0.75 };
    return { x: width * 0.22, y: height * 0.15, w: width * 0.56, h: height * 0.75 };
}

function isBoxInsideZone(box, zone) {
    const centerX = box.x + box.w / 2;
    const bottomY = box.y + box.h * 0.85;
    return centerX >= zone.x && centerX <= (zone.x + zone.w) &&
           bottomY >= zone.y && bottomY <= (zone.y + zone.h);
}

// Label yang sudah digambar pada frame saat ini — untuk menghindari label bertumpuk
let activeLabelRects = [];

function drawLabeledBox(ctx, box, labelText, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(box.x, box.y, box.w, box.h);

    ctx.font = 'bold 13px Segoe UI, sans-serif';
    const textWidth = ctx.measureText(labelText).width;
    const labelW = textWidth + 12;
    const labelH = 22;
    const cvW = ctx.canvas.width;
    const cvH = ctx.canvas.height;

    const overlaps = (x, y, w, h) => activeLabelRects.some(r =>
        x < r.x + r.w && x + w > r.x && y < r.y + r.h && y + h > r.y);

    // Kandidat posisi: atas box, bawah box (bertumpuk ke bawah), kiri & kanan box
    const candidates = [{ x: box.x, y: box.y - labelH - 3 }];
    for (let k = 0; k < 4; k++) candidates.push({ x: box.x, y: box.y + box.h + 3 + k * (labelH + 2) });
    candidates.push({ x: box.x - labelW - 4, y: box.y });
    candidates.push({ x: box.x + box.w + 4, y: box.y });

    const clampPos = (c) => ({
        x: Math.max(0, Math.min(cvW - labelW, c.x)),
        y: Math.max(0, Math.min(cvH - labelH, c.y))
    });

    let pos = null;
    for (const c of candidates) {
        const p = clampPos(c);
        if (!overlaps(p.x, p.y, labelW, labelH)) { pos = p; break; }
    }
    if (!pos) {
        // Semua kandidat tabrakan — pilih yang overlap-nya paling kecil
        let bestScore = Infinity;
        for (const c of candidates) {
            const p = clampPos(c);
            const score = activeLabelRects.reduce((s, r) =>
                s + Math.max(0, Math.min(p.x + labelW, r.x + r.w) - Math.max(p.x, r.x)) *
                    Math.max(0, Math.min(p.y + labelH, r.y + r.h) - Math.max(p.y, r.y)), 0);
            if (score < bestScore) { bestScore = score; pos = p; }
        }
    }

    activeLabelRects.push({ x: pos.x, y: pos.y, w: labelW, h: labelH });
    ctx.fillStyle = color;
    ctx.fillRect(pos.x, pos.y, labelW, labelH);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(labelText, pos.x + 6, pos.y + 15);
}

// Warna kotak untuk orang/wajah tidak dikenal — kuning agar kontras dengan
// kotak biru (dikenal), merah (intruder), dan abu (non-target).
const UNKNOWN_BOX_COLOR = '#facc15';

// Legend kecil di pojok kiri-bawah frame: penanda kuning = orang tak dikenal.
function drawUnknownLegend(ctx) {
    const text = '🟨 TDK = Orang Tak Dikenal';
    ctx.font = 'bold 12px Segoe UI, sans-serif';
    const tw = ctx.measureText(text).width + 30;
    const th = 20;
    const x = 8;
    const y = ctx.canvas.height - th - 8;
    ctx.fillStyle = 'rgba(2,6,23,0.88)';
    ctx.fillRect(x, y, tw, th);
    ctx.strokeStyle = 'rgba(250,204,21,0.8)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, tw - 1, th - 1);
    ctx.fillStyle = UNKNOWN_BOX_COLOR;
    ctx.fillRect(x + 6, y + 5, 10, 10);
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(text, x + 20, y + 14);
}

// ==========================================
// 9. ENGINE DETEKSI 24/7 + FRAME VOTING + WATCHDOG
// ==========================================
const recordCompositeCanvas = document.createElement('canvas');
const recordCompositeCtx = recordCompositeCanvas.getContext('2d');
let isRecordingEventClip = false;

function startDetectionEngine() {
    if (!workerTimer) {
        workerTimer = createAntiSleepWorker();
    }

    const oldCanvas = videoWrapper.querySelector('canvas');
    if (oldCanvas) oldCanvas.remove();

    const overlay = document.createElement('canvas');
    videoWrapper.appendChild(overlay);
    attachZoneDrawingHandlers(overlay);
    const ctx = overlay.getContext('2d');

    const animalMapID = {
        cat: 'Kucing', dog: 'Anjing', bird: 'Burung',
        mouse: 'Tikus/Hewan Kecil', horse: 'Kuda', sheep: 'Kambing/Domba', cow: 'Sapi'
    };
    const vehicleAndItemClasses = ['car', 'motorcycle', 'truck', 'bicycle', 'bus', 'backpack', 'handbag', 'suitcase', 'laptop'];

    workerTimer.onmessage = async () => {
        // Hemat CPU: hentikan semua inferensi saat tab tidak terlihat
        if (document.hidden) return;

        // Interval adaptif: longgarkan jika frame sebelumnya lambat
        if (frameStartedAt && Date.now() - frameStartedAt < detectIntervalMs) return;

        if (currentSourceType === 'cctv' && activeRtspConnection && !userManuallyStopped) {
            if (!video.paused && video.readyState >= 2) {
                if (video.currentTime === lastVideoTimeSeen) {
                    stalledTickCount++;
                    if (stalledTickCount >= 26) {
                        stalledTickCount = 0;
                        setSourceStatus('⚠️ Stream CCTV/DVR membeku, Watchdog menyambung ulang...', true);
                        connectRtspCamera(activeRtspConnection.rtspUrl, activeRtspConnection.cameraName);
                        return;
                    }
                } else {
                    lastVideoTimeSeen = video.currentTime;
                    stalledTickCount = 0;
                }
            }
        }

        if (video.paused || video.ended || isProcessingFrame || isRegisteringDataset) {
            return;
        }

        const vidW = video.videoWidth;
        const vidH = video.videoHeight;
        const cw = video.clientWidth;
        if (!vidW || !cw) return;
        // Tinggi frame video yang sebenarnya — clientHeight ikut menghitung
        // control bar browser, jadi hitung ulang dari aspect ratio video
        // agar overlay & snapshot tidak ikut stretch.
        const dispW = cw;
        const dispH = Math.max(1, Math.round(cw * vidH / vidW));

        isProcessingFrame = true;
        frameStartedAt = Date.now();
        try {
            overlay.width = dispW;
            overlay.height = dispH;
            overlay.style.left = video.offsetLeft + 'px';
            overlay.style.top = video.offsetTop + 'px';
            ctx.clearRect(0, 0, dispW, dispH);
            activeLabelRects.length = 0;

            const scaleX = dispW / vidW;
            const scaleY = dispH / vidH;

            const zoneActive = enableZoneCheckbox.checked;
            const zoneRect = getIntrusionZoneRect(dispW, dispH);
            if (zoneActive) {
                ctx.save();
                ctx.strokeStyle = 'rgba(239, 68, 68, 0.80)';
                ctx.setLineDash([8, 6]);
                ctx.lineWidth = 2;
                ctx.strokeRect(zoneRect.x, zoneRect.y, zoneRect.w, zoneRect.h);
                ctx.fillStyle = 'rgba(239, 68, 68, 0.08)';
                ctx.fillRect(zoneRect.x, zoneRect.y, zoneRect.w, zoneRect.h);
                ctx.fillStyle = '#fca5a5';
                ctx.font = 'bold 11px sans-serif';
                ctx.fillText('ZONA MASUK RUMAH', zoneRect.x + 6, zoneRect.y + 15);
                ctx.restore();
            }

            // Foto statis hanya dianalisis sekali — tick berikutnya cukup gambar zona
            if (currentSourceType === 'image' && imageSourceAnalyzed) return;

            const predictions = await objectDetector.detect(video);
            const faceEngine = faceMatcher ? await getIsolatedFaceEngine() : null;
            const frameCandidates = [];
            const drawnFaceRects = [];
            let anyKnownFaceFound = false;
            let drewUnknownFace = false;

            let fullFrameCandidates = null;
            const getFullFrameFaces = async () => {
                if (fullFrameCandidates !== null) return fullFrameCandidates;
                fullFrameCandidates = [];
                if (!faceEngine || !faceMatcher) return fullFrameCandidates;

                frameSnapCanvas.width = vidW;
                frameSnapCanvas.height = vidH;
                frameSnapCtx.drawImage(video, 0, 0);
                // Analisis foto: deep-scan per-tile untuk menangkap wajah jarak jauh.
                // Video live tetap 1 pass penuh demi menjaga FPS.
                const isPhotoAnalysis = currentSourceType === 'image';
                const fullDets = isPhotoAnalysis
                    ? await deepScanFacesInImage(faceEngine, frameSnapCanvas)
                    : await faceEngine.detectFacesInFrame(frameSnapCanvas.toDataURL('image/jpeg', 0.85));
                const minFacePx = isPhotoAnalysis ? 26 : 34;

                for (const fd of fullDets) {
                    if (fd.box.width < minFacePx || fd.box.height < minFacePx) continue;
                    const fb = {
                        x: fd.box.x * scaleX,
                        y: fd.box.y * scaleY,
                        w: fd.box.width * scaleX,
                        h: fd.box.height * scaleY
                    };
                    const desc = await descriptorWithUpright(faceEngine, frameSnapCanvas, fd);
                    const match = faceMatcher.findBestMatch(new Float32Array(desc));
                    if (match.label === 'unknown') {
                        // Wajah terdeteksi tapi tidak ada di dataset — tetap dilingkari
                        fullFrameCandidates.push({
                            name: null, similarity: 0, conf: '0%', used: false,
                            unknown: true, box: fb
                        });
                        continue;
                    }
                    const similarity = distanceToSimilarityPct(match.distance);
                    fullFrameCandidates.push({
                        name: match.label,
                        similarity,
                        conf: `${similarity}%`,
                        used: false,
                        box: fb
                    });
                }
                return fullFrameCandidates;
            };

            for (const pred of predictions) {
                const [rx, ry, rw, rh] = pred.bbox;
                const box = { x: rx * scaleX, y: ry * scaleY, w: rw * scaleX, h: rh * scaleY };
                const confStr = `${Math.round(pred.score * 100)}%`;

                if (pred.class === 'person' && pred.score > 0.50) {
                    cropCanvas.width = rw;
                    cropCanvas.height = rh;
                    cropCtx.drawImage(video, rx, ry, rw, rh, 0, 0, rw, rh);

                    let matchedPerson = null;
                    let bestSimilaritySeen = null;
                    let nonTargetKnown = false;
                    let personFaceBox = null;

                    if (faceEngine) {
                        const cropRes = await recognizeFaceFromPersonBox(video, vidW, vidH, pred.bbox, faceEngine);
                        bestSimilaritySeen = cropRes.bestSimilarity;
                        personFaceBox = cropRes.faceBox || null;

                        if (cropRes.matched) {
                            const isTarget = isLiveSearchTarget(cropRes.matched.name);
                            if (isTarget) {
                                matchedPerson = cropRes.matched;
                            } else {
                                nonTargetKnown = true;
                                anyKnownFaceFound = true;
                            }
                            const fBox = {
                                x: cropRes.matched.videoBox.x * scaleX,
                                y: cropRes.matched.videoBox.y * scaleY,
                                w: cropRes.matched.videoBox.w * scaleX,
                                h: cropRes.matched.videoBox.h * scaleY
                            };
                            drawLabeledBox(
                                ctx, fBox,
                                `👤 ${cropRes.matched.name}${isTarget ? '' : ' ·NT'}`,
                                isTarget ? '#2563eb' : 'var(--muted)'
                            );
                            drawnFaceRects.push(fBox);
                        } else {
                            const fullFaces = await getFullFrameFaces();
                            const hit = fullFaces.find(rf => {
                                if (rf.used) return false;
                                const cx = rf.box.x + rf.box.w / 2;
                                const cy = rf.box.y + rf.box.h / 2;
                                return cx >= box.x && cx <= (box.x + box.w) &&
                                       cy >= (box.y - box.h * 0.08) && cy <= (box.y + box.h * 0.65);
                            });

                            if (hit) {
                                hit.used = true;
                                if (bestSimilaritySeen === null || hit.similarity > bestSimilaritySeen) {
                                    bestSimilaritySeen = hit.similarity;
                                }
                                if (hit.similarity >= faceSimilarityThreshold) {
                                    const isTarget = isLiveSearchTarget(hit.name);
                                    if (isTarget) {
                                        matchedPerson = hit;
                                    } else {
                                        nonTargetKnown = true;
                                        anyKnownFaceFound = true;
                                    }
                                    drawLabeledBox(
                                        ctx, hit.box,
                                        `👤 ${hit.name}${isTarget ? '' : ' ·NT'}`,
                                        isTarget ? '#2563eb' : 'var(--muted)'
                                    );
                                    drawnFaceRects.push(hit.box);
                                }
                            }
                        }
                    }

                    let courierLabel = null;
                    if (!matchedPerson && !nonTargetKnown && courierDataset.length > 0) {
                        const emb = extractEmbedding(cropCanvas);
                        for (const c of courierDataset) {
                            if (c.embeddings.some(ref => cosineSimilarity(ref, emb) >= 0.78)) {
                                courierLabel = c.name;
                                break;
                            }
                        }
                    }

                    if (!matchedPerson && !nonTargetKnown && !courierLabel) {
                        courierLabel = detectCourierByUniformColor(cropCanvas);
                    }

                    if (matchedPerson) {
                        anyKnownFaceFound = true;
                        frameCandidates.push({ category: 'known', label: matchedPerson.name, confidence: matchedPerson.conf });
                    } else if (nonTargetKnown) {
                        // Wajah dikenal tapi di luar target pencarian live — tanpa event/alarm
                    } else if (courierLabel) {
                        drawLabeledBox(ctx, box, `🛵 ${courierLabel.replace(/\s*\(.*?\)/g, '')}`, '#8b5cf6');
                        frameCandidates.push({ category: 'courier', label: courierLabel, confidence: confStr });
                    } else {
                        const scoreTag = bestSimilaritySeen !== null ? ` [${bestSimilaritySeen}%]` : '';
                        const inZone = zoneActive && isBoxInsideZone(box, zoneRect);
                        // Orang tak dikenal: lingkari WAJAH saja seperti yang dikenal —
                        // prioritas face box dari crop → face box full-frame di dalam
                        // box badan → fallback box badan.
                        let drawBox = null;
                        let isFaceBox = false;
                        if (personFaceBox) {
                            drawBox = {
                                x: personFaceBox.x * scaleX,
                                y: personFaceBox.y * scaleY,
                                w: personFaceBox.w * scaleX,
                                h: personFaceBox.h * scaleY
                            };
                            isFaceBox = true;
                        } else if (faceEngine) {
                            const fullFaces = await getFullFrameFaces();
                            const fh = fullFaces.find(rf => {
                                const cx = rf.box.x + rf.box.w / 2;
                                const cy = rf.box.y + rf.box.h / 2;
                                return cx >= box.x && cx <= box.x + box.w &&
                                       cy >= box.y - box.h * 0.08 && cy <= box.y + box.h * 0.65;
                            });
                            if (fh) {
                                drawBox = fh.box;
                                isFaceBox = true;
                            }
                        }
                        if (!drawBox) drawBox = box;
                        if (inZone) {
                            drawLabeledBox(ctx, drawBox, `🚨 INTR${scoreTag}`, '#ef4444');
                            frameCandidates.push({ category: 'intruder', label: 'Penyusup Masuk Rumah (Tak Dikenal)', confidence: confStr });
                        } else {
                            drawLabeledBox(ctx, drawBox, `⚠️ TDK${scoreTag}`, UNKNOWN_BOX_COLOR);
                            frameCandidates.push({ category: 'unknown', label: 'Orang Tidak Dikenal', confidence: confStr });
                            drewUnknownFace = true;
                        }
                        if (isFaceBox) drawnFaceRects.push(drawBox);
                    }
                } else if (animalMapID[pred.class] && pred.score > 0.5) {
                    const animalName = `🐾 ${animalMapID[pred.class]}`;
                    drawLabeledBox(ctx, box, animalName, '#10b981');
                    frameCandidates.push({ category: 'animal', label: animalName, confidence: confStr });
                } else if (animalDataset.length > 0 && rw > 15 && rh > 15) {
                    cropCanvas.width = rw;
                    cropCanvas.height = rh;
                    cropCtx.drawImage(video, rx, ry, rw, rh, 0, 0, rw, rh);
                    const emb = extractEmbedding(cropCanvas);
                    for (const a of animalDataset) {
                        if (a.embeddings.some(ref => cosineSimilarity(ref, emb) >= 0.80)) {
                            const label = `🐀 ${a.name}`;
                            drawLabeledBox(ctx, box, label, '#10b981');
                            frameCandidates.push({ category: 'animal', label, confidence: confStr });
                        }
                    }
                } else if (objectDataset.length > 0 && vehicleAndItemClasses.includes(pred.class) && rw > 20 && rh > 20) {
                    cropCanvas.width = rw;
                    cropCanvas.height = rh;
                    cropCtx.drawImage(video, rx, ry, rw, rh, 0, 0, rw, rh);
                    const emb = extractEmbedding(cropCanvas);
                    for (const o of objectDataset) {
                        if (o.embeddings.some(ref => cosineSimilarity(ref, emb) >= 0.78)) {
                            drawLabeledBox(ctx, box, `📦 ${o.name}`, '#06b6d4');
                        }
                    }
                }
            }

            if (!anyKnownFaceFound && faceEngine && predictions.filter(p => p.class === 'person' && p.score > 0.5).length === 0) {
                const fullFaces = await getFullFrameFaces();
                fullFaces.forEach(rf => {
                    if (rf.similarity >= faceSimilarityThreshold) {
                        const isTarget = isLiveSearchTarget(rf.name);
                        if (isTarget) {
                            drawLabeledBox(ctx, rf.box, `👤 ${rf.name}`, '#2563eb');
                            frameCandidates.push({ category: 'known', label: rf.name, confidence: rf.conf });
                        } else {
                            drawLabeledBox(ctx, rf.box, `👤 ${rf.name} ·NT`, 'var(--muted)');
                        }
                    } else if (rf.unknown) {
                        drawLabeledBox(ctx, rf.box, `⚠️ TDK`, UNKNOWN_BOX_COLOR);
                        frameCandidates.push({ category: 'unknown', label: 'Wajah Tak Dikenal', confidence: '-' });
                        drewUnknownFace = true;
                    } else {
                        drawLabeledBox(ctx, rf.box, `⚠️ TDK`, UNKNOWN_BOX_COLOR);
                        drewUnknownFace = true;
                    }
                    drawnFaceRects.push(rf.box);
                });
            }

            // Sumber foto: pass tambahan deteksi wajah full-frame agar SEMUA wajah
            // terdeteksi walau COCO-SSD melewatkan box "person"-nya (foto blur/jelek)
            if (currentSourceType === 'image' && faceEngine) {
                const extraFaces = await getFullFrameFaces();
                extraFaces.forEach(rf => {
                    if (rf.used) return;
                    const cx = rf.box.x + rf.box.w / 2;
                    const cy = rf.box.y + rf.box.h / 2;
                    const dup = drawnFaceRects.some(r =>
                        cx >= r.x - 4 && cx <= r.x + r.w + 4 && cy >= r.y - 4 && cy <= r.y + r.h + 4);
                    if (dup) return;
                    rf.used = true;
                    if (rf.unknown) {
                        drawLabeledBox(ctx, rf.box, '⚠️ TDK', UNKNOWN_BOX_COLOR);
                        frameCandidates.push({ category: 'unknown', label: 'Wajah Tak Dikenal', confidence: '-' });
                        drewUnknownFace = true;
                    } else if (rf.similarity >= faceSimilarityThreshold) {
                        const isTarget = isLiveSearchTarget(rf.name);
                        drawLabeledBox(ctx, rf.box, `👤 ${rf.name}${isTarget ? '' : ' ·NT'}`, isTarget ? '#2563eb' : 'var(--muted)');
                        if (isTarget) {
                            anyKnownFaceFound = true;
                            frameCandidates.push({ category: 'known', label: rf.name, confidence: rf.conf });
                        }
                    } else {
                        drawLabeledBox(ctx, rf.box, `⚠️ TDK`, UNKNOWN_BOX_COLOR);
                        frameCandidates.push({ category: 'unknown', label: 'Wajah Tak Dikenal', confidence: '-' });
                        drewUnknownFace = true;
                    }
                    drawnFaceRects.push(rf.box);
                });
            }

            // Legend penanda kuning bila ada orang/wajah tak dikenal di frame
            if (drewUnknownFace) drawUnknownLegend(ctx);

            if (isRecordingEventClip) {
                recordCompositeCtx.drawImage(video, 0, 0, recordCompositeCanvas.width, recordCompositeCanvas.height);
                recordCompositeCtx.drawImage(overlay, 0, 0, recordCompositeCanvas.width, recordCompositeCanvas.height);
            }

            const seenKeysThisFrame = new Set();
            // Sumber foto bersifat one-shot: 1 frame langsung dianggap konfirmasi
            const neededFrames = currentSourceType === 'image' ? 1 : requiredConfirmFrames;
            for (const evt of frameCandidates) {
                const key = `${evt.category}_${evt.label}`;
                seenKeysThisFrame.add(key);
                frameStreakMap[key] = (frameStreakMap[key] || 0) + 1;

                if (frameStreakMap[key] >= neededFrames) {
                    triggerLocalAudioResponse(evt.category);
                    await triggerAutoEventCapture(overlay, evt);
                }
            }

            Object.keys(frameStreakMap).forEach(k => {
                if (!seenKeysThisFrame.has(k)) frameStreakMap[k] = 0;
            });

            if (currentSourceType === 'image') {
                imageSourceAnalyzed = true;
                if (photoAnalysisResolve) {
                    const r = photoAnalysisResolve;
                    photoAnalysisResolve = null;
                    r();
                }
                const summary = [...new Set(frameCandidates.map(e => `${e.label} (${e.category})`))];
                setSourceStatus(
                    summary.length > 0
                        ? `🖼️ Hasil analisis ${currentSourceLabel}: ${summary.join(', ')}`
                        : `🖼️ ${currentSourceLabel}: tidak ada objek/wajah yang terdeteksi.`,
                    false
                );

                // Tampilkan foto utuh dengan semua kotak deteksi dalam 1 frame (full-res)
                const annotated = captureCompositeScreenshotFullRes(overlay);
                const seenItems = new Set();
                const detectedItems = [];
                frameCandidates.forEach(e => {
                    const k = `${e.category}|${e.label}`;
                    if (!seenItems.has(k)) {
                        seenItems.add(k);
                        detectedItems.push(`${e.label} — ${e.category}`);
                    }
                });
                showImageAnalysisResult(annotated, detectedItems);
            }
        } finally {
            isProcessingFrame = false;
            const elapsed = Date.now() - frameStartedAt;
            // Target beban ~60%: periode = 1.5x waktu frame + 100ms
            // memoryPressureLevel memperlambat inferensi saat RAM browser menipis
            const memFloor = memoryPressureLevel === 2 ? 2500 : (memoryPressureLevel === 1 ? 1000 : 250);
            const memCap = memoryPressureLevel === 2 ? 8000 : (memoryPressureLevel === 1 ? 3000 : 1500);
            detectIntervalMs = Math.min(memCap, Math.max(memFloor, Math.round(elapsed * 1.5) + 100));
        }
    };

    workerTimer.postMessage({ cmd: 'start', interval: 250 });
    isLoopRunning = true;
}

// ==========================================
// 10. AUTO-SCREENSHOT, REKAM KLIP 6 DETIK & FILTER LOG
// ==========================================
function captureCompositeScreenshot(overlayCanvas) {
    const snap = document.createElement('canvas');
    snap.width = overlayCanvas.width;
    snap.height = overlayCanvas.height;
    const sCtx = snap.getContext('2d');
    sCtx.drawImage(video, 0, 0, snap.width, snap.height);
    sCtx.drawImage(overlayCanvas, 0, 0, snap.width, snap.height);
    return snap.toDataURL('image/jpeg', 0.82);
}

// Versi full-resolusi untuk sumber foto: overlay digambar pada ukuran display,
// jadi di-scale up ke resolusi video agar kotak & detail wajah tidak pecah.
// Hasilnya juga membuat hover auto-detect konsisten dengan frame yang dianalisis.
function captureCompositeScreenshotFullRes(overlayCanvas) {
    const vw = video.videoWidth || overlayCanvas.width;
    const vh = video.videoHeight || overlayCanvas.height;
    const snap = document.createElement('canvas');
    snap.width = vw;
    snap.height = vh;
    const sCtx = snap.getContext('2d');
    sCtx.drawImage(video, 0, 0, vw, vh);
    sCtx.drawImage(overlayCanvas, 0, 0, overlayCanvas.width, overlayCanvas.height, 0, 0, vw, vh);
    return snap.toDataURL('image/jpeg', 0.85);
}

function recordSixSecondClip(overlayCanvas, eventId) {
    if (isRecordingEventClip || typeof MediaRecorder === 'undefined') return;
    isRecordingEventClip = true;
    recIndicator.style.display = 'block';

    // Pertahankan aspect ratio video (portrait tidak gepeng)
    const srcW = overlayCanvas.width || video.videoWidth || 640;
    const srcH = overlayCanvas.height || video.videoHeight || 360;
    let compW = Math.min(640, srcW);
    let compH = Math.round(compW * srcH / srcW);
    if (compH > 360) { compH = 360; compW = Math.round(compH * srcW / srcH); }
    recordCompositeCanvas.width = compW;
    recordCompositeCanvas.height = compH;
    recordCompositeCtx.drawImage(video, 0, 0, recordCompositeCanvas.width, recordCompositeCanvas.height);
    recordCompositeCtx.drawImage(overlayCanvas, 0, 0, recordCompositeCanvas.width, recordCompositeCanvas.height);

    try {
        const stream = recordCompositeCanvas.captureStream(12);
        const recorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
        const chunks = [];

        recorder.ondataavailable = e => {
            if (e.data && e.data.size > 0) chunks.push(e.data);
        };

        recorder.onstop = async () => {
            isRecordingEventClip = false;
            recIndicator.style.display = 'none';
            const blob = new Blob(chunks, { type: 'video/webm' });
            const reader = new FileReader();
            reader.onloadend = async () => {
                try {
                    await fetch(`/api/events/${eventId}/clip`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ videoBase64: reader.result })
                    });
                    await refreshEventsFeed();
                } catch (e) {}
            };
            reader.readAsDataURL(blob);
        };

        recorder.start();
        setTimeout(() => {
            if (recorder.state !== 'inactive') recorder.stop();
        }, 6000);
    } catch (e) {
        isRecordingEventClip = false;
        recIndicator.style.display = 'none';
    }
}

async function triggerAutoEventCapture(overlayCanvas, evt) {
    const now = Date.now();
    const key = `${evt.category}_${evt.label}`;
    if (eventSaveCooldown[key] && (now - eventSaveCooldown[key] < SAVE_COOLDOWN_MS)) {
        return;
    }
    eventSaveCooldown[key] = now;

    const screenshotBase64 = captureCompositeScreenshot(overlayCanvas);
    const videoTime = formatSeconds(video.currentTime || 0);

    try {
        const res = await fetch('/api/events', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                ...evt,
                sourceLabel: currentSourceLabel,
                videoTime,
                screenshotBase64
            })
        });
        if (res.ok) {
            const data = await res.json();
            await refreshEventsFeed();
            if (data.event && ['intruder', 'unknown', 'courier', 'animal'].includes(evt.category)) {
                recordSixSecondClip(overlayCanvas, data.event.id);
            }
        }
    } catch (e) {
        console.error('Gagal menyimpan event:', e);
    }
}

manualSnapBtn.addEventListener('click', async () => {
    const overlay = videoWrapper.querySelector('canvas');
    if (!overlay) return alert('Putar video atau kamera terlebih dahulu.');
    eventSaveCooldown['known_Snapshot Manual'] = 0;
    await triggerAutoEventCapture(overlay, {
        category: 'known',
        label: 'Snapshot Manual',
        confidence: '100%'
    });
});

function updateFilterCounts() {
    const counts = { all: allEventsCache.length, intruder: 0, unknown: 0, courier: 0, animal: 0, known: 0 };
    allEventsCache.forEach(ev => {
        if (counts[ev.category] !== undefined) counts[ev.category]++;
    });

    const labels = {
        all: `Semua (${counts.all})`,
        intruder: `🚨 Penyusup (${counts.intruder})`,
        unknown: `⚠️ Asing (${counts.unknown})`,
        courier: `🛵 Kurir (${counts.courier})`,
        animal: `🐾 Hewan (${counts.animal})`,
        known: `✅ Dikenal (${counts.known})`
    };

    eventFilterBar.querySelectorAll('.filter-pill').forEach(btn => {
        const f = btn.dataset.filter;
        if (labels[f]) btn.innerText = labels[f];
    });
}

function renderFilteredEvents() {
    updateFilterCounts();
    const list = activeEventFilter === 'all'
        ? allEventsCache
        : allEventsCache.filter(ev => ev.category === activeEventFilter);

    if (list.length === 0) {
        eventsFeed.innerHTML = '<span style="font-size:12px;color:var(--muted);">Tidak ada kejadian untuk filter ini.</span>';
        return;
    }

    eventsFeed.innerHTML = '';
    // Batasi 50 event terbaru — ratusan <img> screenshot membengkakkan DOM & memori
    list.slice(0, 50).forEach(ev => {
        const card = document.createElement('div');
        card.className = `event-card ${ev.category}`;
        const clipUrlJs = String(ev.clipUrl || '').replace(/'/g, "\\'");
        const shotUrlJs = String(ev.screenshotUrl || '').replace(/'/g, "\\'");
        const clipBtn = ev.clipUrl
            ? `<button class="btn-secondary" style="padding:2px 7px;font-size:11px;margin-top:4px;" onclick="openVideoPreview('${clipUrlJs}')">🎬 Putar Klip 6s</button>`
            : '';

        card.innerHTML = `
            <img src="${escHtml(ev.screenshotUrl)}" alt="Screenshot" title="${escHtml(ev.label)} • ${escHtml(ev.timestamp)}" onclick="openPreview('${shotUrlJs}')">
            <div class="event-info">
                <div class="event-title">${escHtml(ev.label)}</div>
                <div class="event-meta">Sumber: ${escHtml(ev.sourceLabel)} • Posisi: ${escHtml(ev.videoTime)}</div>
                <div class="event-meta">Waktu: ${escHtml(ev.timestamp)} (${escHtml(ev.confidence)})</div>
                ${clipBtn}
            </div>
        `;
        eventsFeed.appendChild(card);
    });
}

eventFilterBar.querySelectorAll('.filter-pill').forEach(btn => {
    btn.addEventListener('click', () => {
        eventFilterBar.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeEventFilter = btn.dataset.filter;
        renderFilteredEvents();
    });
});

async function refreshEventsFeed() {
    const res = await fetch('/api/events');
    allEventsCache = await res.json();
    renderFilteredEvents();
}

window.openPreview = (url) => {
    if (!url) return;
    const mImg = document.getElementById('modalImg');
    const mVid = document.getElementById('modalVideo');
    mVid.pause();
    mVid.style.display = 'none';
    mImg.src = url;
    mImg.style.display = 'block';
    document.getElementById('mediaModal').style.display = 'flex';
};

window.openVideoPreview = (url) => {
    const mImg = document.getElementById('modalImg');
    const mVid = document.getElementById('modalVideo');
    mImg.style.display = 'none';
    mVid.src = url;
    mVid.style.display = 'block';
    document.getElementById('mediaModal').style.display = 'flex';
    mVid.play();
};

window.closeMediaModal = () => {
    const mVid = document.getElementById('modalVideo');
    mVid.pause();
    document.getElementById('mediaModal').style.display = 'none';
};

clearEventsBtn.addEventListener('click', async () => {
    if (!confirm('Hapus seluruh riwayat log, screenshot, dan klip video?')) return;
    await fetch('/api/events', { method: 'DELETE' });
    await refreshEventsFeed();
});

// ==========================================
// 11. BOT TELEGRAM SNAPSHOT COMMAND POLLER (/cek)
// ==========================================
function startTelegramCommandPoller() {
    setInterval(async () => {
        try {
            const res = await fetch('/api/telegram/poll-command');
            const data = await res.json();
            if (!data.takeSnapshot) return;

            const overlay = videoWrapper.querySelector('canvas');
            if (!overlay || video.readyState < 2 || video.videoWidth === 0) {
                await fetch('/api/telegram/snapshot', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ errorMsg: 'Kamera di browser belum memutar video.' })
                });
                return;
            }

            const screenshotBase64 = captureCompositeScreenshot(overlay);
            await fetch('/api/telegram/snapshot', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ screenshotBase64, sourceLabel: currentSourceLabel })
            });
        } catch (e) {}
    }, 2000);
}

// ==========================================
// 12. PENCARIAN MENIT:DETIK + SCREENSHOT + RIWAYAT TERSIMPAN
// ==========================================
function formatSeconds(sec) {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

const scanSnapCanvas = document.createElement('canvas');
const scanSnapCtx = scanSnapCanvas.getContext('2d');

function captureScanFrameWithBox(scannerVideo, targetLabel, boxCoords) {
    const vw = scannerVideo.videoWidth || 640;
    const vh = scannerVideo.videoHeight || 360;
    const maxW = 560;
    const scale = vw > maxW ? (maxW / vw) : 1;

    scanSnapCanvas.width = Math.round(vw * scale);
    scanSnapCanvas.height = Math.round(vh * scale);
    scanSnapCtx.drawImage(scannerVideo, 0, 0, scanSnapCanvas.width, scanSnapCanvas.height);

    if (boxCoords) {
        const bx = boxCoords.x * scale;
        const by = boxCoords.y * scale;
        const bw = boxCoords.w * scale;
        const bh = boxCoords.h * scale;

        scanSnapCtx.strokeStyle = '#10b981';
        scanSnapCtx.lineWidth = 3;
        scanSnapCtx.strokeRect(bx, by, bw, bh);

        scanSnapCtx.font = 'bold 12px Segoe UI, sans-serif';
        const tw = scanSnapCtx.measureText(targetLabel).width;
        const ty = by > 22 ? by - 20 : by;
        scanSnapCtx.fillStyle = '#10b981';
        scanSnapCtx.fillRect(bx, ty, tw + 10, 20);
        scanSnapCtx.fillStyle = '#ffffff';
        scanSnapCtx.fillText(targetLabel, bx + 5, ty + 14);
    }

    return scanSnapCanvas.toDataURL('image/jpeg', 0.80);
}

function showImageAnalysisResult(dataUrl, items) {
    dsHoverCache.delete(ANALYSIS_HOVER_CACHE_KEY);
    clearAnalysisOverlay();
    attachAnalysisImageHoverIdentify();
    imageAnalysisImg.src = dataUrl;
    imageAnalysisList.innerHTML = items.length > 0
        ? items.map(t => `• ${escHtml(t)}`).join('<br>')
        : 'Tidak ada objek/wajah yang terdeteksi.';
    imageAnalysisBox.style.display = 'block';
}

function showScanOccurrencePreview(targetName, formattedTime, confidenceStr, imgSrc) {
    if (!imgSrc) {
        scanPreviewBox.style.display = 'none';
        return;
    }
    scanPreviewImg.src = imgSrc;
    scanPreviewTitle.innerText = `🎯 Ditemukan: ${targetName} pada menit ${formattedTime}`;
    scanPreviewMeta.innerText = confidenceStr
        ? `Tingkat Kecocokan: ${confidenceStr} • Sumber: ${currentSourceLabel}`
        : `Sumber: ${currentSourceLabel}`;
    scanPreviewBox.style.display = 'flex';
}

scanVideoBtn.addEventListener('click', async () => {
    if (!video.currentSrc || video.srcObject || currentSourceType !== 'file') {
        return alert('Fitur Scan Menit:Detik berlaku untuk sumber File Video (MP4) atau Link YouTube (non-Live).');
    }
    const selected = searchTargetSelect.value;
    if (!selected) return alert('Pilih target terlebih dahulu.');

    const [category, targetName] = selected.split('|');

    scanVideoBtn.disabled = true;
    scanProgressWrap.style.display = 'block';
    scanProgressFill.style.width = '0%';
    scanResultsBox.style.display = 'none';
    scanPreviewBox.style.display = 'none';
    timestampList.innerHTML = '';

    const scanner = document.createElement('video');
    scanner.src = video.currentSrc;
    scanner.muted = true;
    scanner.crossOrigin = 'anonymous';

    await new Promise(resolve => { scanner.onloadedmetadata = resolve; });
    if (scanner.readyState < 2) {
        await new Promise(resolve => {
            scanner.onloadeddata = resolve;
            scanner.onerror = resolve;
        });
    }

    const duration = scanner.duration;
    const step = 1;
    const foundHits = [];
    const faceEngine = await getIsolatedFaceEngine();

    const seekScannerTo = (sec) => new Promise((resolve, reject) => {
        if (Math.abs((scanner.currentTime || 0) - sec) < 0.01) return resolve();
        const timer = setTimeout(() => reject(new Error('Timeout saat memindai frame video.')), 10000);
        scanner.onseeked = () => { clearTimeout(timer); resolve(); };
        try { scanner.currentTime = sec; } catch (e) { clearTimeout(timer); reject(e); }
    });

    try {
    for (let t = 0; t <= duration; t += step) {
        await seekScannerTo(t);

        const pct = Math.min(100, Math.round((t / duration) * 100));
        scanProgressFill.style.width = `${pct}%`;
        scanStatus.innerText = `Memindai "${targetName}" (Min. ${faceSimilarityThreshold}%): ${formatSeconds(t)} / ${formatSeconds(duration)} (${pct}%)`;

        let matched = false;
        let hitBox = null;
        let hitConf = '';
        const preds = await objectDetector.detect(scanner);

        if (category === 'people' && faceMatcher) {
            for (const p of preds) {
                if (p.class === 'person' && p.score > 0.50) {
                    const res = await recognizeFaceFromPersonBox(scanner, scanner.videoWidth, scanner.videoHeight, p.bbox, faceEngine);
                    if (res.matched && res.matched.name === targetName) {
                        matched = true;
                        hitConf = res.matched.conf;
                        const [rx, ry, rw, rh] = p.bbox;
                        hitBox = { x: rx, y: ry, w: rw, h: rh };
                        break;
                    }
                }
            }
            if (!matched) {
                frameSnapCanvas.width = scanner.videoWidth;
                frameSnapCanvas.height = scanner.videoHeight;
                frameSnapCtx.drawImage(scanner, 0, 0);
                const dets = await faceEngine.detectFacesInFrame(frameSnapCanvas.toDataURL('image/jpeg', 0.85));
                for (const d of dets) {
                    if (d.box.width < 34 || d.box.height < 34) continue;
                    const m = faceMatcher.findBestMatch(new Float32Array(d.descriptor));
                    const sim = distanceToSimilarityPct(m.distance);
                    if (m.label === targetName && sim >= faceSimilarityThreshold) {
                        matched = true;
                        hitConf = `${sim}%`;
                        hitBox = { x: d.box.x, y: d.box.y, w: d.box.width, h: d.box.height };
                        break;
                    }
                }
            }
        } else {
            const targetList = category === 'couriers' ? courierDataset : (category === 'animals' ? animalDataset : objectDataset);
            const targetObj = targetList.find(item => item.name === targetName);
            if (targetObj) {
                for (const p of preds) {
                    const [rx, ry, rw, rh] = p.bbox;
                    if (rw < 20 || rh < 20) continue;
                    cropCanvas.width = rw;
                    cropCanvas.height = rh;
                    cropCtx.drawImage(scanner, rx, ry, rw, rh, 0, 0, rw, rh);
                    const emb = extractEmbedding(cropCanvas);
                    if (targetObj.embeddings.some(ref => cosineSimilarity(ref, emb) >= 0.78)) {
                        matched = true;
                        hitConf = `${Math.round(p.score * 100)}%`;
                        hitBox = { x: rx, y: ry, w: rw, h: rh };
                        break;
                    }
                }
            }
        }

        if (matched) {
            const snapDataUrl = captureScanFrameWithBox(scanner, `${targetName} (${hitConf})`, hitBox);
            foundHits.push({
                sec: Math.floor(t),
                confidence: hitConf,
                thumbnail: snapDataUrl
            });
        }
    }
    } catch (scanErr) {
        scanStatus.innerText = `❌ Scan gagal: ${scanErr.message || scanErr}`;
        scanVideoBtn.disabled = false;
        scanProgressWrap.style.display = 'none';
        return;
    } finally {
        try { scanner.pause(); scanner.removeAttribute('src'); scanner.load(); } catch (e) {}
    }

    const grouped = [];
    if (foundHits.length > 0) {
        let start = foundHits[0].sec;
        let prev = foundHits[0].sec;
        let firstThumb = foundHits[0].thumbnail;
        let firstConf = foundHits[0].confidence;

        for (let i = 1; i < foundHits.length; i++) {
            if (foundHits[i].sec <= prev + step + 1) {
                prev = foundHits[i].sec;
            } else {
                grouped.push({
                    seconds: start,
                    formatted: start === prev ? formatSeconds(start) : `${formatSeconds(start)} - ${formatSeconds(prev)}`,
                    confidence: firstConf,
                    thumbnail: firstThumb
                });
                start = prev = foundHits[i].sec;
                firstThumb = foundHits[i].thumbnail;
                firstConf = foundHits[i].confidence;
            }
        }
        grouped.push({
            seconds: start,
            formatted: start === prev ? formatSeconds(start) : `${formatSeconds(start)} - ${formatSeconds(prev)}`,
            confidence: firstConf,
            thumbnail: firstThumb
        });
    }

    scanVideoBtn.disabled = false;
    scanStatus.innerText = `Selesai! Ditemukan ${grouped.length} kemunculan untuk "${targetName}". Klik kartu menit di bawah untuk melihat screenshot & memutar momen tersebut.`;

    activeScanResult = {
        targetName,
        targetCategory: category,
        sourceLabel: currentSourceLabel,
        timestamps: grouped
    };

    scanResultsBox.style.display = 'block';
    if (grouped.length === 0) {
        timestampList.innerHTML = `<span style="color:#ef4444;font-size:12px;">"${targetName}" tidak ditemukan dalam video ini.</span>`;
    } else {
        grouped.forEach((item, index) => {
            const card = document.createElement('div');
            card.className = 'time-badge-card' + (index === 0 ? ' active' : '');
            card.innerHTML = `
                <img src="${item.thumbnail}" alt="Momen ${item.formatted}" title="Target: ${escHtml(targetName)} • Waktu: ${item.formatted}">
                <div class="time-badge-label">▶ ${item.formatted}</div>
            `;
            card.onclick = () => {
                timestampList.querySelectorAll('.time-badge-card').forEach(c => c.classList.remove('active'));
                card.classList.add('active');
                video.currentTime = item.seconds;
                video.play();
                showScanOccurrencePreview(targetName, item.formatted, item.confidence, item.thumbnail);
            };
            timestampList.appendChild(card);
        });

        showScanOccurrencePreview(targetName, grouped[0].formatted, grouped[0].confidence, grouped[0].thumbnail);
    }
});

saveSearchBtn.addEventListener('click', async () => {
    if (!activeScanResult || activeScanResult.timestamps.length === 0) return alert('Tidak ada data kemunculan.');
    saveSearchBtn.disabled = true;
    saveSearchBtn.innerText = 'Menyimpan...';
    try {
        const res = await fetch('/api/save-search', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(activeScanResult)
        });
        if (res.ok) {
            await loadSavedSearches();
            alert('Hasil pencarian & screenshot berhasil disimpan!');
        }
    } finally {
        saveSearchBtn.disabled = false;
        saveSearchBtn.innerText = '💾 Simpan Riwayat';
    }
});

exportCsvBtn.addEventListener('click', () => {
    if (!activeScanResult || activeScanResult.timestamps.length === 0) return;
    let csv = 'Target,Kategori,Sumber Video,Waktu Kemunculan,Detik\n';
    activeScanResult.timestamps.forEach(t => {
        csv += `"${activeScanResult.targetName}","${activeScanResult.targetCategory}","${activeScanResult.sourceLabel}","${t.formatted}",${t.seconds}\n`;
    });
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `scan_${activeScanResult.targetName.replace(/\s+/g, '_')}.csv`;
    link.click();
});

async function loadSavedSearches() {
    const res = await fetch('/api/saved-searches');
    const list = await res.json();
    if (list.length === 0) {
        savedSearchesContainer.innerHTML = '';
        return;
    }
    savedSearchesContainer.innerHTML = '<div style="font-size:12px;color:var(--muted);margin-bottom:4px;font-weight:600;">Riwayat Scan Tersimpan:</div>';
    list.slice(0, 10).forEach(rec => {
        const div = document.createElement('div');
        div.className = 'saved-search-item';
        const badges = rec.timestamps.map(t => {
            const safeThumb = (t.thumbnailUrl || '').replace(/'/g, "\\'");
            const safeFmt = escHtml(t.formatted || '');
            const safeConf = escHtml(t.confidence || '');
            const safeNameJs = String(rec.targetName || '').replace(/'/g, "\\'");
            return `<span class="mini-badge" onclick="jumpVideoWithPreview(${t.seconds}, '${safeNameJs}', '${safeFmt.replace(/'/g, "\\'")}', '${safeConf.replace(/'/g, "\\'")}', '${safeThumb}')">▶ ${safeFmt}</span>`;
        }).join('');

        div.innerHTML = `
            <div class="saved-search-header">
                <div><b>${escHtml(rec.targetName)}</b> <span style="color:var(--muted);">(${escHtml(rec.savedAt)})</span></div>
                <button class="btn-danger" style="padding:2px 8px;font-size:11px;" onclick="deleteSavedSearch(${rec.id})">🗑️ Hapus</button>
            </div>
            <div>${badges}</div>
        `;
        savedSearchesContainer.appendChild(div);
    });
}

window.deleteSavedSearch = async (id) => {
    if (!confirm('Hapus riwayat scan tersimpan ini?')) return;
    const res = await fetch(`/api/saved-searches/${id}`, { method: 'DELETE' });
    if (res.ok) {
        await loadSavedSearches();
    }
};

window.jumpVideoWithPreview = (sec, targetName, formattedTime, confidenceStr, thumbUrl) => {
    if (currentSourceType === 'file' && video.currentSrc) {
        video.currentTime = sec;
        video.play();
    }
    if (thumbUrl) {
        showScanOccurrencePreview(targetName, formattedTime, confidenceStr, thumbUrl);
    }
};

// ==========================================
// 13. TES EMAIL SMTP, PENGATURAN PERINGATAN & AUDIT DATASET
// ==========================================
testEmailBtn.addEventListener('click', async () => {
    const payload = {
        host: document.getElementById('emailHost').value.trim(),
        port: document.getElementById('emailPort').value,
        user: document.getElementById('emailUser').value.trim(),
        pass: document.getElementById('emailPass').value,
        to: document.getElementById('emailTo').value.trim()
    };

    testEmailBtn.disabled = true;
    testEmailBtn.innerText = '⏳ Menguji SMTP & Mengirim Email...';
    testEmailStatus.style.display = 'block';
    testEmailStatus.style.color = 'var(--accent)';
    testEmailStatus.innerText = 'Menghubungkan ke server SMTP...';
    showTaskProgress('Menghubungi server SMTP & mengirim email uji...');

    try {
        const res = await fetch('/api/test-email', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Tes email gagal.');

        testEmailStatus.style.color = 'var(--success)';
        testEmailStatus.innerText = `✅ ${data.message}`;
    } catch (err) {
        testEmailStatus.style.color = 'var(--danger)';
        testEmailStatus.innerText = `❌ ${err.message}`;
    } finally {
        hideTaskProgress();
        testEmailBtn.disabled = false;
        testEmailBtn.innerText = '✉️ Tes Kirim Email SMTP';
    }
});

function updateGuardBadgeUI(cfg) {
    const active = cfg && cfg.isCurrentlyAlerting;
    if (active) {
        guardStatePill.innerText = '🚨 SIAGA AKTIF';
        guardStatePill.style.color = 'var(--danger)';
        guardStatePill.style.borderColor = '#ef4444';
    } else {
        guardStatePill.innerText = '🔕 Mode Diam (Log Saja)';
        guardStatePill.style.color = 'var(--muted)';
        guardStatePill.style.borderColor = 'var(--border)';
    }
}

alertMasterToggle.addEventListener('change', () => {
    alertMasterLabel.innerText = alertMasterToggle.checked ? 'Mode: Peringatan Aktif' : 'Mode: Tanpa Peringatan';
});

async function loadAlertConfig() {
    const res = await fetch('/api/alert-config');
    const cfg = await res.json();
    cachedAlertConfig = cfg;
    updateGuardBadgeUI(cfg);

    alertMasterToggle.checked = cfg.enabled;
    alertMasterLabel.innerText = cfg.enabled ? 'Mode: Peringatan Aktif' : 'Mode: Tanpa Peringatan';
    document.getElementById('alertCooldown').value = cfg.cooldownSeconds || 30;
    document.getElementById('retentionDays').value = cfg.retentionDays ?? 7;

    document.getElementById('trigIntruder').checked = cfg.triggers.intruder;
    document.getElementById('trigUnknown').checked = cfg.triggers.unknown;
    document.getElementById('trigCourier').checked = cfg.triggers.courier;
    document.getElementById('trigAnimal').checked = cfg.triggers.animal;
    document.getElementById('trigKnown').checked = cfg.triggers.known;

    document.getElementById('schedEnabled').checked = cfg.schedule.enabled;
    document.getElementById('schedStart').value = cfg.schedule.startTime || '22:00';
    document.getElementById('schedEnd').value = cfg.schedule.endTime || '06:00';

    document.getElementById('sirenEnabled').checked = cfg.audio.sirenEnabled;
    document.getElementById('courierTtsEnabled').checked = cfg.audio.courierTtsEnabled;
    document.getElementById('courierPhrase').value = cfg.audio.courierPhrase || '';

    document.getElementById('tgEnabled').checked = cfg.telegram.enabled;
    document.getElementById('tgBotToken').value = cfg.telegram.botToken || '';
    document.getElementById('tgChatId').value = cfg.telegram.chatId || '';
    document.getElementById('tgBotPassword').value = cfg.telegram.botPassword || '';

    document.getElementById('emailEnabled').checked = cfg.email.enabled;
    document.getElementById('emailHost').value = cfg.email.host;
    document.getElementById('emailPort').value = cfg.email.port;
    document.getElementById('emailUser').value = cfg.email.user;
    document.getElementById('emailPass').value = cfg.email.pass;
    document.getElementById('emailTo').value = cfg.email.to;

    document.getElementById('waEnabled').checked = cfg.whatsapp.enabled;
    document.getElementById('waProvider').value = cfg.whatsapp.provider;
    document.getElementById('waPhone').value = cfg.whatsapp.phone;
    document.getElementById('waApiKey').value = cfg.whatsapp.apiKey;
    document.getElementById('waApiUrl').value = cfg.whatsapp.apiUrl;
}

saveAlertConfigBtn.addEventListener('click', async () => {
    const payload = {
        enabled: alertMasterToggle.checked,
        cooldownSeconds: Number(document.getElementById('alertCooldown').value) || 30,
        retentionDays: Number(document.getElementById('retentionDays').value) || 0,
        triggers: {
            intruder: document.getElementById('trigIntruder').checked,
            unknown: document.getElementById('trigUnknown').checked,
            courier: document.getElementById('trigCourier').checked,
            animal: document.getElementById('trigAnimal').checked,
            known: document.getElementById('trigKnown').checked
        },
        schedule: {
            enabled: document.getElementById('schedEnabled').checked,
            startTime: document.getElementById('schedStart').value || '22:00',
            endTime: document.getElementById('schedEnd').value || '06:00'
        },
        audio: {
            sirenEnabled: document.getElementById('sirenEnabled').checked,
            courierTtsEnabled: document.getElementById('courierTtsEnabled').checked,
            courierPhrase: document.getElementById('courierPhrase').value.trim()
        },
        telegram: {
            enabled: document.getElementById('tgEnabled').checked,
            botToken: document.getElementById('tgBotToken').value.trim(),
            chatId: document.getElementById('tgChatId').value.trim(),
            botPassword: document.getElementById('tgBotPassword').value.trim()
        },
        email: {
            enabled: document.getElementById('emailEnabled').checked,
            host: document.getElementById('emailHost').value,
            port: document.getElementById('emailPort').value,
            user: document.getElementById('emailUser').value,
            pass: document.getElementById('emailPass').value,
            to: document.getElementById('emailTo').value
        },
        whatsapp: {
            enabled: document.getElementById('waEnabled').checked,
            provider: document.getElementById('waProvider').value,
            phone: document.getElementById('waPhone').value,
            apiKey: document.getElementById('waApiKey').value,
            apiUrl: document.getElementById('waApiUrl').value
        }
    };

    const res = await fetch('/api/alert-config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
    if (res.ok) {
        await loadAlertConfig();
        alert('Seluruh pengaturan berhasil disimpan!');
    }
});

manualCleanupBtn.addEventListener('click', async () => {
    showTaskProgress('Membersihkan file lama sesuai retensi...');
    const res = await fetch('/api/cleanup', { method: 'POST' });
    const data = await res.json();
    hideTaskProgress();
    await refreshEventsFeed();
    alert(data.message);
});

registerForm.addEventListener('submit', async (e) => {
    e.preventDefault();

    const targetCategory = regCategorySelect.value;
    const targetName = regNameInput.value.trim();
    const selectedFiles = Array.from(document.getElementById('regPhotosInput').files);

    if (!targetName || selectedFiles.length === 0) return;

    isRegisteringDataset = true;
    regSubmitBtn.disabled = true;
    regSubmitBtn.innerText = 'Mengaudit & Memproses...';

    datasetResultBanner.style.display = 'none';
    qualityAuditBox.innerHTML = '';
    qualityAuditBox.style.display = 'none';
    datasetProgressBox.style.display = 'block';
    datasetProgressFill.style.width = '5%';

    appendDatasetLog(`🚀 Memulai audit kualitas & pendaftaran "${targetName}" (${targetCategory})`, true);

    try {
        const validFiles = [];
        const computedVectors = [];
        const wantAugment = !!(document.getElementById('regAugmentCheck') || {}).checked;
        const augmentCount = wantAugment
            ? Math.max(0, Math.min(4, parseInt((document.getElementById('regAugmentCount') || {}).value, 10) || 0))
            : 0;

        for (let i = 0; i < selectedFiles.length; i++) {
            const file = selectedFiles[i];
            const pct = Math.round(((i + 0.4) / selectedFiles.length) * 65);
            datasetProgressFill.style.width = `${pct}%`;
            datasetStepText.innerText = `Tahap 1/3: Mengaudit foto ${i + 1}/${selectedFiles.length} (${file.name})...`;

            await yieldUI();
            const { img, file: uploadFile } = await prepareDatasetImage(file);
            const audit = await auditPhotoForDataset(img, uploadFile.name, targetCategory);
            renderAuditReportItem(audit);

            if (audit.passed && audit.vector) {
                validFiles.push(uploadFile);
                computedVectors.push(audit.vector);
                appendDatasetLog(`✅ [${i + 1}/${selectedFiles.length}] "${file.name}" LOLOS AUDIT.`);

                // Augmentasi offline: variasi flip/miring/rotasi/cahaya —
                // tetap lewat audit yang sama agar hanya varian berkualitas yang disimpan.
                if (augmentCount > 0) {
                    const variants = await generateAugmentedFiles(img, uploadFile.name, augmentCount);
                    let kept = 0;
                    for (const v of variants) {
                        const va = await auditPhotoForDataset(v.img, v.file.name, targetCategory);
                        if (va.passed && va.vector) {
                            validFiles.push(v.file);
                            computedVectors.push(va.vector);
                            kept++;
                        }
                    }
                    if (kept > 0) appendDatasetLog(`   🪄 "${uploadFile.name}" +${kept} variasi otomatis ikut diaudit & disimpan.`);
                }
            } else {
                appendDatasetLog(`❌ [${i + 1}/${selectedFiles.length}] "${file.name}" DITOLAK: ${audit.reasons.join(' | ')}`);
            }
        }

        if (validFiles.length === 0) {
            datasetProgressBox.style.display = 'none';
            datasetResultBanner.style.display = 'block';
            datasetResultBanner.className = 'dataset-banner warning';
            datasetResultBanner.innerHTML = `⚠️ <b>Tidak ada foto yang lolos syarat dataset.</b>`;
            return;
        }

        datasetProgressFill.style.width = '78%';
        datasetStepText.innerText = `Tahap 2/3: Menyimpan ${validFiles.length} foto valid...`;
        await yieldUI();

        const formData = new FormData();
        formData.append('category', targetCategory);
        formData.append('name', targetName);
        validFiles.forEach(f => formData.append('photos', f));

        const res = await fetch('/api/register', { method: 'POST', body: formData });
        const resultData = await res.json();
        if (!res.ok) throw new Error(resultData.error || 'Gagal menyimpan foto.');

        const vectorMap = {};
        if (Array.isArray(resultData.files)) {
            resultData.files.forEach((savedName, idx) => {
                if (computedVectors[idx]) {
                    const baseKey = `${resultData.category}/${resultData.name}/${savedName}`;
                    vectorMap[resultData.category === 'people' ? faceVectorKey(baseKey) : baseKey] = computedVectors[idx];
                }
            });
        }

        if (Object.keys(vectorMap).length > 0) {
            await fetch('/api/vectors', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ vectors: vectorMap })
            });
        }

        const regGroup = (regGroupInput.value || '').trim().replace(/[^\w \-.]/g, '').replace(/\s+/g, ' ').slice(0, 60);
        if (regGroup) {
            try {
                await assignDatasetGroup(resultData.category, resultData.name, regGroup);
                appendDatasetLog(`🏷️ "${resultData.name}" dimasukkan ke grup "${regGroup}".`);
            } catch (e) {
                appendDatasetLog(`⚠️ Gagal menyimpan grup: ${e.message}`);
            }
        }

        datasetProgressFill.style.width = '92%';
        datasetStepText.innerText = `Tahap 3/3: Memuat ulang indeks AI...`;
        await yieldUI();
        await loadDatasets(false);

        datasetProgressBox.style.display = 'none';
        datasetResultBanner.style.display = 'block';
        datasetResultBanner.className = 'dataset-banner success';
        datasetResultBanner.innerHTML = `✅ <b>Selesai!</b> Dataset <b>"${resultData.name}"</b> (${validFiles.length}/${selectedFiles.length} foto) siap dikenali AI.`;
        registerForm.reset();
        updateTargetFolderPreview();
    } catch (err) {
        datasetProgressBox.style.display = 'none';
        datasetResultBanner.style.display = 'block';
        datasetResultBanner.className = 'dataset-banner error';
        datasetResultBanner.innerText = `❌ Gagal: ${err.message}`;
    } finally {
        isRegisteringDataset = false;
        regSubmitBtn.disabled = false;
        regSubmitBtn.innerText = 'Audit & Simpan Dataset';
    }
});

// ==========================================
// 13b. VARIAN GAMBAR DATASET OFFLINE (tanpa AI/cloud)
// ==========================================
let aiGenItems = []; // { img: canvas, file: File, label: string }

document.getElementById('aiGenBtn').addEventListener('click', async () => {
    const statusEl = document.getElementById('aiGenStatus');
    const resultsEl = document.getElementById('aiGenResults');
    const saveBtn = document.getElementById('aiGenSaveBtn');
    const genBtn = document.getElementById('aiGenBtn');
    const spinner = document.getElementById('aiGenSpinner');

    resultsEl.innerHTML = '';
    document.getElementById('aiGenWarning').style.display = 'none';
    saveBtn.style.display = 'none';
    spinner.style.display = 'none';
    aiGenItems = [];

    const file = document.getElementById('regPhotosInput').files[0];
    if (!file) { statusEl.innerText = '❌ Pilih dulu foto referensi (foto pertama) di input foto dataset.'; return; }
    if (!document.getElementById('regNameInput').value.trim()) { statusEl.innerText = '❌ Isi Nama Target dulu.'; return; }

    genBtn.disabled = true;
    genBtn.innerText = 'Membuat...';
    spinner.style.display = 'inline-block';
    statusEl.innerText = '⏳ Membuat 12 varian offline (flip, rotasi, miring, zoom, cahaya)...';

    try {
        const { img } = await prepareDatasetImage(file);
        aiGenItems = await generateAugmentedFiles(img, file.name, AUGMENT_OPS.length);
        if (!aiGenItems.length) throw new Error('Gagal membuat varian gambar.');

        aiGenItems.forEach((it, idx) => {
            const card = document.createElement('div');
            card.style.cssText = 'border:1px solid var(--border);border-radius:8px;padding:6px;background:var(--card);';
            card.innerHTML =
                `<label style="display:flex;align-items:center;gap:4px;font-size:10.5px;color:var(--muted);cursor:pointer;">
                    <input type="checkbox" class="ai-gen-check" data-idx="${idx}" checked> centang
                </label>
                <img src="${it.img.toDataURL('image/jpeg', 0.85)}" style="width:100%;border-radius:4px;display:block;margin-top:4px;" alt="${escHtml(it.label)}">
                <div style="font-size:10px;color:var(--muted);margin-top:3px;word-break:break-word;">${escHtml(it.label)}</div>`;
            resultsEl.appendChild(card);
        });
        saveBtn.style.display = 'inline-block';
        statusEl.innerText = `✅ ${aiGenItems.length} varian dibuat 100% offline. Centang yang dipakai lalu klik Simpan — tiap varian tetap melewati audit kualitas.`;
    } catch (e) {
        statusEl.innerText = '❌ ' + e.message;
    } finally {
        genBtn.disabled = false;
        genBtn.innerText = '🪄 Buat 12 Varian';
        spinner.style.display = 'none';
    }
});

document.getElementById('aiGenSaveBtn').addEventListener('click', async () => {
    const statusEl = document.getElementById('aiGenStatus');
    const saveBtn = document.getElementById('aiGenSaveBtn');
    const checked = Array.from(document.querySelectorAll('.ai-gen-check:checked'))
        .map(c => parseInt(c.dataset.idx, 10)).filter(i => aiGenItems[i]);
    if (!checked.length) { statusEl.innerText = '❌ Centang minimal 1 gambar untuk disimpan.'; return; }

    const category = document.getElementById('regCategorySelect').value;
    const name = document.getElementById('regNameInput').value.trim();
    if (!name) { statusEl.innerText = '❌ Isi Nama Target dulu.'; return; }

    saveBtn.disabled = true;
    statusEl.innerText = `⏳ Mengaudit ${checked.length} varian...`;
    try {
        const validFiles = [];
        const computedVectors = [];
        for (let k = 0; k < checked.length; k++) {
            const it = aiGenItems[checked[k]];
            const audit = await auditPhotoForDataset(it.img, it.file.name, category);
            if (audit.passed && audit.vector) {
                validFiles.push(it.file);
                computedVectors.push(audit.vector);
            } else {
                appendDatasetLog(`❌ Varian "${it.label}" DITOLAK audit: ${audit.reasons.join(' | ')}`);
            }
        }
        if (!validFiles.length) {
            statusEl.innerText = '❌ Semua varian gagal audit — tidak ada yang disimpan.';
            return;
        }

        statusEl.innerText = `⏳ Menyimpan ${validFiles.length} varian ke dataset "${name}"...`;
        const formData = new FormData();
        formData.append('category', category);
        formData.append('name', name);
        validFiles.forEach(f => formData.append('photos', f));
        const res = await fetch('/api/register', { method: 'POST', body: formData });
        const resultData = await res.json();
        if (!res.ok) throw new Error(resultData.error || 'Gagal menyimpan foto.');

        const vectorMap = {};
        if (Array.isArray(resultData.files)) {
            resultData.files.forEach((savedName, idx) => {
                if (computedVectors[idx]) {
                    const baseKey = `${resultData.category}/${resultData.name}/${savedName}`;
                    vectorMap[resultData.category === 'people' ? faceVectorKey(baseKey) : baseKey] = computedVectors[idx];
                }
            });
        }
        if (Object.keys(vectorMap).length > 0) {
            await fetch('/api/vectors', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ vectors: vectorMap })
            });
        }
        await loadDatasets(false);
        statusEl.innerText = `✅ ${validFiles.length} varian tersimpan ke dataset "${resultData.name}".`;
        document.getElementById('aiGenResults').innerHTML = '';
        saveBtn.style.display = 'none';
        aiGenItems = [];
        appendDatasetLog(`🪄 ${validFiles.length} varian offline disimpan ke "${resultData.name}".`);
    } catch (e) {
        statusEl.innerText = '❌ ' + e.message;
    } finally {
        saveBtn.disabled = false;
    }
});

// ==========================================
// 14. DATASET DARI FOTO GRUP (MULTI-WAJAH BERLABEL)
// ==========================================
let groupFaceItems = []; // { canvas, name }

detectGroupFacesBtn.addEventListener('click', async () => {
    const file = groupPhotoInput.files[0];
    if (!file) return alert('Pilih file foto grup terlebih dahulu.');

    detectGroupFacesBtn.disabled = true;
    detectGroupFacesBtn.innerText = 'Mendeteksi...';
    groupFaceStatus.innerText = 'Menganalisis wajah dalam foto...';
    showTaskProgress('Mendeteksi wajah dalam foto grup...');
    groupFaceResults.style.display = 'none';
    groupFaceResults.innerHTML = '';
    const variantBtn = document.getElementById('groupFaceVariantBtn');
    const variantResults = document.getElementById('groupFaceVariantResults');
    if (variantBtn) variantBtn.style.display = 'none';
    if (variantResults) { variantResults.style.display = 'none'; variantResults.innerHTML = ''; }
    saveGroupFacesBtn.style.display = 'none';
    groupFaceItems = [];

    try {
        const { img } = await prepareDatasetImage(file);
        const fullCanvas = document.createElement('canvas');
        fullCanvas.width = img.naturalWidth || img.width;
        fullCanvas.height = img.naturalHeight || img.height;
        fullCanvas.getContext('2d').drawImage(img, 0, 0, fullCanvas.width, fullCanvas.height);

        const faceEngine = await getIsolatedFaceEngine();
        const dets = await faceEngine.detectFacesInFrame(fullCanvas.toDataURL('image/jpeg', 0.9));

        const usable = (dets || []).filter(d => d.box.width >= 45 && d.box.height >= 45);
        if (usable.length === 0) {
            groupFaceStatus.innerText = 'Tidak ada wajah yang terdeteksi dalam foto ini.';
            return;
        }

        groupFaceStatus.innerText = `${usable.length} wajah terdeteksi. Ketik nama untuk tiap wajah yang ingin disimpan, lalu klik Simpan.`;

        const wrap = document.createElement('div');
        wrap.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;';

        for (const d of usable) {
            const pad = Math.round(Math.max(d.box.width, d.box.height) * 0.45);
            const sx = Math.max(0, Math.floor(d.box.x - pad));
            const sy = Math.max(0, Math.floor(d.box.y - pad));
            const sw = Math.min(fullCanvas.width - sx, Math.ceil(d.box.width + pad * 2));
            const sh = Math.min(fullCanvas.height - sy, Math.ceil(d.box.height + pad * 2));

            const crop = document.createElement('canvas');
            crop.width = sw;
            crop.height = sh;
            crop.getContext('2d').drawImage(fullCanvas, sx, sy, sw, sh, 0, 0, sw, sh);

            const item = { canvas: crop, name: '', include: true, existingMatch: null, variants: [] };

            // Cocokkan wajah crop dengan dataset existing (faceMatcher)
            try {
                const cropDets = await faceEngine.detectFacesInCrop(crop.toDataURL('image/jpeg', 0.9));
                if (cropDets && cropDets.length > 0 && faceMatcher) {
                    let bestMatch = null;
                    for (const cd of cropDets) {
                        const m = faceMatcher.findBestMatch(new Float32Array(cd.descriptor));
                        if (m && m.label !== 'unknown' && (!bestMatch || m.distance < bestMatch.distance)) {
                            bestMatch = m;
                        }
                    }
                    if (bestMatch) {
                        const sim = distanceToSimilarityPct(bestMatch.distance);
                        if (sim >= faceSimilarityThreshold) {
                            item.existingMatch = { name: bestMatch.label, similarity: sim };
                            item.name = bestMatch.label;
                            item.include = false; // default: tidak disimpan ulang
                        }
                    }
                }
            } catch (e) {}

            groupFaceItems.push(item);

            const card = document.createElement('div');
            card.style.cssText = 'background:var(--card);border:1px solid var(--border);border-radius:6px;padding:6px;text-align:center;';

            const thumb = document.createElement('img');
            thumb.src = crop.toDataURL('image/jpeg', 0.8);
            thumb.title = item.name
                ? `${item.name}${item.existingMatch ? ` (sudah terdaftar: ${item.existingMatch.name} ${item.existingMatch.similarity}%)` : ''}`
                : `Wajah #${groupFaceItems.length + 1} — ketik nama di bawah`;
            thumb.style.cssText = 'width:100%;height:90px;object-fit:cover;border-radius:4px;background:#000;';

            if (item.existingMatch) {
                const dupBadge = document.createElement('div');
                dupBadge.style.cssText = 'font-size:10.5px;font-weight:700;color:var(--success);margin-top:5px;line-height:1.3;';
                dupBadge.innerText = `✅ Sudah terdaftar: ${item.existingMatch.name} (${item.existingMatch.similarity}%)`;
                card.appendChild(thumb);
                card.appendChild(dupBadge);
            } else {
                card.appendChild(thumb);
            }

            const nameInput = document.createElement('input');
            nameInput.type = 'text';
            nameInput.placeholder = 'Nama orang...';
            nameInput.setAttribute('list', 'peopleNamesDatalist');
            nameInput.value = item.name;
            nameInput.style.cssText = 'width:100%;margin-top:6px;padding:5px 7px;font-size:12px;';
            nameInput.addEventListener('input', () => { item.name = nameInput.value.trim(); });

            const saveLabel = document.createElement('label');
            saveLabel.style.cssText = 'display:flex;align-items:center;justify-content:center;gap:4px;font-size:11px;color:var(--subtle);margin-top:5px;cursor:pointer;';
            const includeCb = document.createElement('input');
            includeCb.type = 'checkbox';
            includeCb.checked = item.include;
            includeCb.addEventListener('change', () => { item.include = includeCb.checked; });
            saveLabel.appendChild(includeCb);
            saveLabel.appendChild(document.createTextNode(item.existingMatch ? 'Simpan ulang ke dataset' : 'Simpan'));

            const sizeLabel = document.createElement('div');
            sizeLabel.style.cssText = 'font-size:10px;color:var(--muted);margin-top:3px;';
            sizeLabel.innerText = `Wajah ${Math.round(d.box.width)}×${Math.round(d.box.height)} px`;

            card.appendChild(nameInput);
            card.appendChild(saveLabel);
            card.appendChild(sizeLabel);
            wrap.appendChild(card);
        }

        groupFaceResults.appendChild(wrap);
        groupFaceResults.style.display = 'block';
        const dupCount = groupFaceItems.filter(i => i.existingMatch).length;
        if (dupCount > 0) {
            groupFaceStatus.innerText += ` — ${dupCount} wajah SUDAH terdaftar (default tidak disimpan ulang, centang untuk simpan lagi).`;
        }
        if (variantBtn) variantBtn.style.display = 'inline-block';
        saveGroupFacesBtn.style.display = 'inline-block';
    } catch (err) {
        groupFaceStatus.innerText = `❌ Gagal memproses foto: ${err.message}`;
    } finally {
        hideTaskProgress();
        detectGroupFacesBtn.disabled = false;
        detectGroupFacesBtn.innerText = 'Deteksi Wajah';
    }
});

// Buat 12 varian offline untuk tiap wajah terdeteksi yang sudah diberi nama
const groupFaceVariantBtn = document.getElementById('groupFaceVariantBtn');
if (groupFaceVariantBtn) {
    groupFaceVariantBtn.addEventListener('click', async () => {
        const resultsEl = document.getElementById('groupFaceVariantResults');
        const targets = groupFaceItems
            .map((it, fi) => ({ it, fi }))
            .filter(x => x.it.include && x.it.name);
        if (targets.length === 0) {
            alert('Centang & isi nama minimal 1 wajah terlebih dahulu.');
            return;
        }

        groupFaceVariantBtn.disabled = true;
        groupFaceVariantBtn.innerText = 'Membuat varian...';
        groupFaceStatus.innerText = 'Membuat 12 varian offline per wajah (flip, rotasi, miring, zoom, cahaya)...';
        resultsEl.innerHTML = '';
        resultsEl.style.display = 'block';

        try {
            for (const { it, fi } of targets) {
                await yieldUI();
                it.variants = await generateAugmentedFiles(it.canvas, `wajah_${fi + 1}`, AUGMENT_OPS.length);
                it.variants.forEach(v => { v.include = true; });

                const section = document.createElement('div');
                section.style.cssText = 'margin-bottom:10px;';
                const header = document.createElement('div');
                header.style.cssText = 'font-size:12px;font-weight:700;color:var(--accent);margin-bottom:5px;';
                header.innerText = `🪄 ${it.name} — wajah #${fi + 1} (${it.variants.length} varian)`;
                const grid = document.createElement('div');
                grid.style.cssText = 'display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:6px;';

                it.variants.forEach((v, vi) => {
                    const card = document.createElement('div');
                    card.style.cssText = 'border:1px solid var(--border);border-radius:6px;padding:4px;background:var(--card);';
                    card.innerHTML =
                        `<label style="display:flex;align-items:center;gap:3px;font-size:10px;color:var(--muted);cursor:pointer;">
                            <input type="checkbox" class="gfv-check" data-face="${fi}" data-var="${vi}" checked>
                        </label>
                        <img src="${v.img.toDataURL('image/jpeg', 0.8)}" style="width:100%;border-radius:4px;display:block;margin-top:3px;" alt="${escHtml(v.label)}">
                        <div style="font-size:9.5px;color:var(--muted);margin-top:3px;line-height:1.25;">${escHtml(v.label)}</div>`;
                    card.querySelector('.gfv-check').addEventListener('change', (e) => {
                        it.variants[vi].include = e.target.checked;
                    });
                    grid.appendChild(card);
                });

                section.appendChild(header);
                section.appendChild(grid);
                resultsEl.appendChild(section);
            }
            groupFaceStatus.innerText = `✅ ${targets.length} wajah × 12 varian dibuat. Centang varian yang dipakai, lalu klik Simpan.`;
        } catch (e) {
            groupFaceStatus.innerText = `❌ Gagal membuat varian: ${e.message}`;
        } finally {
            groupFaceVariantBtn.disabled = false;
            groupFaceVariantBtn.innerText = '🪄 Buat 12 Varian/Wajah';
        }
    });
}

function canvasToJpegFile(canvas, filename) {
    return new Promise((resolve, reject) => {
        canvas.toBlob(blob => {
            if (!blob) return reject(new Error('Gagal membuat file gambar.'));
            resolve(new File([blob], filename, { type: 'image/jpeg' }));
        }, 'image/jpeg', 0.92);
    });
}

saveGroupFacesBtn.addEventListener('click', async () => {
    const labeled = groupFaceItems.filter(it => it.include && it.name);
    if (labeled.length === 0) return alert('Centang minimal 1 wajah dan beri namanya untuk disimpan.');

    const targetCategory = groupCategorySelect ? groupCategorySelect.value : 'people';
    const categoryLabels = { people: 'Orang', couriers: 'Kurir/Ojol', animals: 'Hewan', objects: 'Benda' };
    const categoryLabel = categoryLabels[targetCategory] || targetCategory;

    isRegisteringDataset = true;
    saveGroupFacesBtn.disabled = true;
    saveGroupFacesBtn.innerText = 'Menyimpan...';

    datasetResultBanner.style.display = 'none';
    qualityAuditBox.innerHTML = '';
    qualityAuditBox.style.display = 'none';
    datasetLogBox.innerHTML = '';
    datasetProgressBox.style.display = 'block';
    datasetProgressFill.style.width = '5%';

    const byName = new Map();
    labeled.forEach((it, idx) => {
        const key = it.name.toLowerCase();
        if (!byName.has(key)) byName.set(key, { name: it.name, items: [] });
        byName.get(key).items.push({ item: it, idx });
    });

    const faceGroupName = (groupFaceGroupInput.value || '').trim().replace(/[^\w \-.]/g, '').replace(/\s+/g, ' ').slice(0, 60);
    const savedNames = [];

    try {
        const total = byName.size;
        const totalFaces = labeled.length;
        let done = 0;
        let processedFaces = 0;
        for (const { name, items } of byName.values()) {
            datasetStepText.innerText = `Foto grup: memproses "${name}" (${done + 1}/${total})...`;

            const validFiles = [];
            const computedVectors = [];

            for (const { item, idx } of items) {
                await yieldUI();
                processedFaces++;
                datasetProgressFill.style.width = `${5 + Math.round((processedFaces / totalFaces) * 90)}%`;
                const audit = await auditPhotoForDataset(item.canvas, `wajah_${idx + 1}.jpg`, targetCategory);
                renderAuditReportItem({ ...audit, fileName: `${name} — wajah ${idx + 1}` });
                if (audit.passed && audit.vector) {
                    validFiles.push(await canvasToJpegFile(item.canvas, `wajah_${idx + 1}.jpg`));
                    computedVectors.push(audit.vector);
                    appendDatasetLog(`✅ Wajah ${idx + 1} → "${name}" LOLOS audit.`);

                    // Varian offline opsional: hasil "Buat 12 Varian/Wajah" yang dicentang
                    const chosenVariants = (item.variants || []).filter(v => v.include);
                    if (chosenVariants.length > 0) {
                        let vOk = 0;
                        for (const v of chosenVariants) {
                            await yieldUI();
                            const va = await auditPhotoForDataset(v.img, v.file.name, targetCategory);
                            if (va.passed && va.vector) {
                                validFiles.push(v.file);
                                computedVectors.push(va.vector);
                                vOk++;
                            } else {
                                appendDatasetLog(`⚠️ Varian "${v.label}" wajah ${idx + 1} DITOLAK: ${va.reasons.join(' | ')}`);
                            }
                        }
                        appendDatasetLog(`🪄 Wajah ${idx + 1} → "${name}": ${vOk}/${chosenVariants.length} varian offline lolos audit.`);
                    }
                } else {
                    appendDatasetLog(`❌ Wajah ${idx + 1} → "${name}" DITOLAK: ${audit.reasons.join(' | ')}`);
                }
            }

            if (validFiles.length > 0) {
                const formData = new FormData();
                formData.append('category', targetCategory);
                formData.append('name', name);
                validFiles.forEach(f => formData.append('photos', f));

                const res = await fetch('/api/register', { method: 'POST', body: formData });
                const resultData = await res.json();
                if (!res.ok) throw new Error(resultData.error || `Gagal menyimpan "${name}".`);

                const vectorMap = {};
                if (Array.isArray(resultData.files)) {
                    resultData.files.forEach((savedName, i) => {
                        if (computedVectors[i]) {
                            const baseKey = `${resultData.category}/${resultData.name}/${savedName}`;
                            vectorMap[resultData.category === 'people' ? faceVectorKey(baseKey) : baseKey] = computedVectors[i];
                        }
                    });
                }
                if (Object.keys(vectorMap).length > 0) {
                    await fetch('/api/vectors', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ vectors: vectorMap })
                    });
                }
                appendDatasetLog(`💾 "${name}": ${validFiles.length} foto wajah disimpan ke dataset.`);
                savedNames.push(resultData.name);
            }
            done++;
        }

        if (faceGroupName && savedNames.length > 0) {
            for (const n of savedNames) {
                try {
                    await assignDatasetGroup(targetCategory, n, faceGroupName);
                } catch (e) {
                    appendDatasetLog(`⚠️ Gagal menyimpan grup untuk "${n}": ${e.message}`);
                }
            }
            appendDatasetLog(`🏷️ ${savedNames.length} target dimasukkan ke grup "${faceGroupName}".`);
        }

        datasetProgressBox.style.display = 'none';
        datasetProgressFill.style.width = '100%';
        datasetResultBanner.style.display = 'block';
        datasetResultBanner.className = 'dataset-banner success';
        datasetResultBanner.innerHTML = `✅ <b>Selesai!</b> ${labeled.length} wajah berlabel dari foto grup disimpan ke dataset <b>${categoryLabel}</b>.`;
        await loadDatasets();
        groupFaceResults.style.display = 'none';
        groupFaceResults.innerHTML = '';
        const vb = document.getElementById('groupFaceVariantBtn');
        const vr = document.getElementById('groupFaceVariantResults');
        if (vb) vb.style.display = 'none';
        if (vr) { vr.style.display = 'none'; vr.innerHTML = ''; }
        saveGroupFacesBtn.style.display = 'none';
        groupFaceItems = [];
        groupFaceStatus.innerText = 'Selesai. Upload foto grup lain untuk menambah data.';
    } catch (err) {
        datasetProgressBox.style.display = 'none';
        datasetResultBanner.style.display = 'block';
        datasetResultBanner.className = 'dataset-banner error';
        datasetResultBanner.innerText = `❌ Gagal: ${err.message}`;
    } finally {
        isRegisteringDataset = false;
        saveGroupFacesBtn.disabled = false;
        saveGroupFacesBtn.innerText = '💾 Simpan Wajah Berlabel ke Dataset';
    }
});

// ===== Tema & Layout Switcher =====
(function initUiPrefs() {
    const themeSelect = document.getElementById('themeSelect');
    const layoutSelect = document.getElementById('layoutSelect');
    if (!themeSelect || !layoutSelect) return;

    const currentTheme = [...document.documentElement.classList].find(c => c.startsWith('theme-'))?.replace('theme-', '') || 'midnight';
    const currentLayout = [...document.documentElement.classList].find(c => c.startsWith('layout-'))?.replace('layout-', '') || 'default';
    themeSelect.value = currentTheme;
    layoutSelect.value = currentLayout;

    themeSelect.addEventListener('change', () => {
        document.documentElement.classList.remove('theme-midnight', 'theme-light', 'theme-forest', 'theme-sunset');
        if (themeSelect.value !== 'midnight') document.documentElement.classList.add('theme-' + themeSelect.value);
        try { localStorage.setItem('ai_cctv_theme_v1', themeSelect.value); } catch (e) {}
    });

    layoutSelect.addEventListener('change', () => {
        document.documentElement.classList.remove('layout-default', 'layout-wide', 'layout-equal', 'layout-stack', 'layout-theater');
        if (layoutSelect.value !== 'default') document.documentElement.classList.add('layout-' + layoutSelect.value);
        try { localStorage.setItem('ai_cctv_layout_v1', layoutSelect.value); } catch (e) {}
    });
})();

// ===== Fit ukuran elemen video sesuai aspect ratio asli =====
// Mencegah video portrait ter-stretch karena width:100% + max-height.
(function initVideoFit() {
    const VIDEO_CONTROLS_H = 42;
    function fitVideoDisplay() {
        if (!video.videoWidth || !videoWrapper) return;
        const maxW = videoWrapper.clientWidth;
        const maxH = (window.innerWidth <= 640 ? 320 : 520) - VIDEO_CONTROLS_H;
        if (maxW <= 0 || maxH <= 0) return;
        const s = Math.min(maxW / video.videoWidth, maxH / video.videoHeight, 2);
        video.style.width = Math.max(160, Math.round(video.videoWidth * s)) + 'px';
        video.style.height = 'auto';
    }
    video.addEventListener('loadedmetadata', fitVideoDisplay);
    window.addEventListener('resize', fitVideoDisplay);
})();

// ===== Update Sistem AI =====
(function initSystemUpdate() {
    const checkUpdateBtn = document.getElementById('checkUpdateBtn');
    const runUpdateBtn = document.getElementById('runUpdateBtn');
    const updateResultBox = document.getElementById('updateResultBox');
    const updateLogBox = document.getElementById('updateLogBox');
    const appVersionLabel = document.getElementById('appVersionLabel');
    const nodeVersionLabel = document.getElementById('nodeVersionLabel');
    if (!checkUpdateBtn) return;

    let lastLogCount = 0;
    let updatePollTimer = null;
    let outdatedPackages = [];
    let lastUpdateWarnings = [];

    async function refreshSystemInfo() {
        try {
            const r = await fetch('/api/system/info');
            const d = await r.json();
            if (appVersionLabel) appVersionLabel.innerText = `v${d.version || '-'} (${d.ramMB ? d.ramMB + ' MB RAM' : '-'})`;
            if (nodeVersionLabel) nodeVersionLabel.innerText = d.node || '-';
        } catch (e) {}
    }

    function renderUpdateResult(packages, warnings, audit) {
        outdatedPackages = packages || [];
        lastUpdateWarnings = warnings || [];
        updateResultBox.style.display = 'block';
        if (outdatedPackages.length === 0 && !(audit && Array.isArray(audit.details) && audit.details.length)) {
            updateResultBox.innerHTML = '<span style="color:var(--success);">✅ Semua dependensi sudah versi terbaru & tidak ada celah keamanan.</span>';
            runUpdateBtn.disabled = true;
        } else {
            const warningHtml = lastUpdateWarnings.length
                ? `<div style="background:rgba(245,158,11,0.12);border:1px solid #f59e0b;color:var(--warn);padding:6px 8px;border-radius:6px;margin-bottom:6px;font-size:11.5px;">` +
                  `<b>⚠️ Peringatan update di luar range:</b><br>` +
                  lastUpdateWarnings.map(w => `• ${escHtml(w)}`).join('<br>') +
                  `<br><span style="color:var(--muted);">Sistem akan otomatis rollback bila update merusak aplikasi.</span></div>`
                : '';
            const sevColor = { critical: '#dc2626', high: '#ef4444', moderate: '#f59e0b', low: '#94a3b8' };
            const auditDetails = (audit && Array.isArray(audit.details)) ? audit.details : [];
            const auditHtml = auditDetails.length
                ? `<div style="background:rgba(239,68,68,0.12);border:1px solid #ef4444;color:var(--danger);padding:6px 8px;border-radius:6px;margin-bottom:6px;font-size:11.5px;">` +
                  `<b>🛡️ npm audit: ${audit.critical} critical, ${audit.high} high, ${audit.moderate} moderate, ${audit.low} low</b>` +
                  auditDetails.map(d => {
                      const fixTxt = !d.fixAvailable
                          ? '<span style="color:var(--danger);font-weight:700;">✖ tidak ada fix otomatis</span>'
                          : (d.fixInfo && d.fixInfo.isMajor)
                              ? `<span style="color:var(--warn);font-weight:700;">⚠ fix MAJOR → ${escHtml(d.fixInfo.version || '?')} (berisiko merusak — update manual)</span>`
                              : `<span style="color:var(--success);font-weight:700;">✔ fix non-breaking tersedia${d.fixInfo && d.fixInfo.version ? ' → ' + escHtml(d.fixInfo.version) : ''}</span>`;
                      const affected = (d.effects && d.effects.length)
                          ? `<br><span style="color:var(--subtle);">🔗 Paket terdampak: ${d.effects.map(escHtml).join(', ')}</span>`
                          : '';
                      const usage = d.usage
                          ? `<br><span style="color:var(--subtle);">📄 File/fitur terdampak: ${escHtml(d.usage)}</span>`
                          : '';
                      const via = (d.via && d.via.length)
                          ? `<br><span style="color:var(--subtle);">CVE: ${d.via.map(escHtml).join('; ')}</span>`
                          : '';
                      const rangeTxt = d.range ? ` <span style="color:var(--muted);">rentan: ${escHtml(d.range)}</span>` : '';
                      return `<div style="margin-top:6px;padding-top:6px;border-top:1px dashed rgba(255,255,255,0.15);">` +
                        `<b style="color:var(--text);">${escHtml(d.name)}</b> ` +
                        `<span style="color:${sevColor[d.severity] || '#f59e0b'};font-weight:700;">[${escHtml(d.severity)}]</span>${rangeTxt}` +
                        `<br>${fixTxt}${affected}${usage}${via}</div>`;
                  }).join('') +
                  `<div style="margin-top:8px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;">` +
                  `<button type="button" id="auditFixBtn" class="btn-secondary" style="padding:4px 10px;font-size:11px;">🛠️ Perbaiki Celah (npm audit fix — hanya fix aman)</button>` +
                  `<span style="color:var(--muted);font-size:10.5px;">Fix major/breaking tidak diterapkan otomatis. Backup & rollback otomatis.</span></div>` +
                  `</div>`
                : '';
            const rows = outdatedPackages.map(p => {
                const willInstall = p.wanted && p.wanted !== p.current ? p.wanted : null;
                const newerMajor = p.latest && p.latest !== (willInstall || p.current);
                return `<div style="padding:3px 0;border-bottom:1px dashed var(--border);">` +
                `<b style="color:var(--text);">${escHtml(p.name)}</b> ` +
                `<span style="color:var(--muted);">${escHtml(p.current)} → ` +
                (willInstall
                    ? `<b style="color:var(--accent);">${escHtml(willInstall)}</b>` +
                      (newerMajor ? ` <span style="color:var(--subtle);">(terbaru: ${escHtml(p.latest)} — butuh update manual)</span>` : '')
                    : `<span style="color:var(--subtle);">${escHtml(p.current)}</span> <span style="color:var(--subtle);">(terbaru: ${escHtml(p.latest)} — di luar range, update manual)</span>`)
                + `</span></div>`;
            }).join('');
            const pkgHtml = outdatedPackages.length
                ? `<div style="color:var(--warn);font-weight:700;margin-bottom:4px;">⬆️ ${outdatedPackages.length} paket bisa diupdate:</div>` + rows
                : '';
            updateResultBox.innerHTML = warningHtml + auditHtml + pkgHtml;
            runUpdateBtn.disabled = outdatedPackages.length === 0;
        }
    }

    function appendUpdateLogs(lines) {
        if (!lines || !lines.length) return;
        const fresh = lines.slice(lastLogCount);
        lastLogCount = lines.length;
        if (!fresh.length) return;
        updateLogBox.style.display = 'block';
        updateLogBox.innerText += fresh.join('\n') + '\n';
        updateLogBox.scrollTop = updateLogBox.scrollHeight;
    }

    function startUpdatePolling() {
        if (updatePollTimer) clearInterval(updatePollTimer);
        lastLogCount = 0;
        updateLogBox.innerText = '';
        updateLogBox.style.display = 'block';
        checkUpdateBtn.disabled = true;
        runUpdateBtn.disabled = true;
        updatePollTimer = setInterval(async () => {
            try {
                const r = await fetch('/api/system/update/status');
                const d = await r.json();
                appendUpdateLogs(d.log);
                if (!d.running) {
                    clearInterval(updatePollTimer);
                    updatePollTimer = null;
                    checkUpdateBtn.disabled = false;
                    runUpdateBtn.disabled = outdatedPackages.length === 0;
                    if (d.phase === 'done') {
                        updateResultBox.style.display = 'block';
                        updateResultBox.innerHTML = '<span style="color:var(--success);font-weight:700;">✔ Update selesai! Server restart otomatis — tunggu beberapa detik lalu refresh halaman.</span>';
                        // Segarkan daftar outdated setelah update
                        setTimeout(() => checkUpdateBtn.click(), 1500);
                    } else {
                        updateResultBox.style.display = 'block';
                        updateResultBox.innerHTML = '<span style="color:var(--danger);font-weight:700;">✖ Update gagal — lihat log di bawah.</span>';
                    }
                }
            } catch (e) {}
        }, 1000);
    }

    checkUpdateBtn.addEventListener('click', async () => {
        checkUpdateBtn.disabled = true;
        checkUpdateBtn.innerText = 'Memeriksa...';
        showTaskProgress('Memeriksa update dependensi AI (npm outdated)...');
        try {
            const r = await fetch('/api/system/update/check');
            const d = await r.json();
            if (d.error) {
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ ${escHtml(d.error)}</span>`;
            } else {
                renderUpdateResult(d.packages, d.warnings, d.audit);
            }
        } catch (e) {
            updateResultBox.style.display = 'block';
            updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ Gagal cek update: ${escHtml(e.message)}</span>`;
        } finally {
            hideTaskProgress();
            checkUpdateBtn.disabled = false;
            checkUpdateBtn.innerText = '🔍 Cek Update';
        }
    });

    runUpdateBtn.addEventListener('click', async () => {
        if (!outdatedPackages.length) return;
        let warnText = '';
        if (lastUpdateWarnings.length) {
            warnText = '\n\n⚠️ PERINGATAN update di luar range / major version:\n' +
                lastUpdateWarnings.map(w => '• ' + w).join('\n') +
                '\n\nSistem akan otomatis rollback bila update merusak aplikasi.';
        }
        if (!confirm(`Update ${outdatedPackages.length} paket dependensi via npm update?${warnText}\n\nServer perlu di-restart setelah selesai.`)) return;
        try {
            const r = await fetch('/api/system/update', { method: 'POST' });
            const d = await r.json();
            if (d.error) {
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ ${escHtml(d.error)}</span>`;
                return;
            }
            startUpdatePolling();
        } catch (e) {
            updateResultBox.style.display = 'block';
            updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ Gagal memulai update: ${escHtml(e.message)}</span>`;
        }
    });

    // Tombol "Perbaiki Celah" di dalam hasil audit (delegasi karena innerHTML dinamis)
    updateResultBox.addEventListener('click', async (e) => {
        if (!e.target || e.target.id !== 'auditFixBtn') return;
        if (!confirm('Jalankan npm audit fix?\n\n• Hanya memperbaiki celah dengan fix NON-BREAKING\n• Fix major/breaking (mis. nodemailer 6→11) tidak disentuh\n• Backup package.json/lock dibuat otomatis, rollback bila gagal')) return;
        try {
            const r = await fetch('/api/system/audit/fix', { method: 'POST' });
            const d = await r.json();
            if (d.error) {
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ ${escHtml(d.error)}</span>`;
                return;
            }
            startUpdatePolling();
        } catch (err) {
            updateResultBox.style.display = 'block';
            updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ Gagal memulai perbaikan celah: ${escHtml(err.message)}</span>`;
        }
    });

    // Update binary yt-dlp (penting saat YouTube sering gagal load)
    const updateYtDlpBtn = document.getElementById('updateYtDlpBtn');
    if (updateYtDlpBtn) {
        updateYtDlpBtn.addEventListener('click', async () => {
            updateYtDlpBtn.disabled = true;
            updateYtDlpBtn.innerText = 'Mengupdate...';
            showTaskProgress('Mengupdate yt-dlp ke versi terbaru...');
            try {
                const r = await fetch('/api/system/ytdlp/update', { method: 'POST' });
                const d = await r.json();
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = d.success
                    ? `<span style="color:var(--success);font-weight:700;">✔ yt-dlp berhasil diupdate — server restart otomatis.</span><div style="margin-top:4px;color:var(--muted);font-size:11px;white-space:pre-wrap;">${escHtml(d.output || '')}</div>`
                    : `<span style="color:var(--warn);font-weight:700;">⚠️ Update yt-dlp selesai dengan status non-ideal.</span><div style="margin-top:4px;color:var(--muted);font-size:11px;white-space:pre-wrap;">${escHtml(d.output || d.error || '')}</div>`;
            } catch (e) {
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ Gagal update yt-dlp: ${escHtml(e.message)}</span>`;
            } finally {
                hideTaskProgress();
                updateYtDlpBtn.disabled = false;
                updateYtDlpBtn.innerText = '🔄 Update yt-dlp';
            }
        });
    }

    // Update bobot model AI (face-api, COCO-SSD, MobileNet)
    const updateModelsBtn = document.getElementById('updateModelsBtn');
    const modelInfoLabel = document.getElementById('modelInfoLabel');
    let modelPollTimer = null;
    let modelLastLogCount = 0;

    async function refreshModelInfo() {
        try {
            const r = await fetch('/api/system/models/info');
            const d = await r.json();
            if (modelInfoLabel) modelInfoLabel.innerText = `Model AI lokal: ${d.sizeMB} MB (${d.fileCount} file) di ${d.dir}`;
        } catch (e) {}
    }

    function startModelUpdatePolling() {
        if (modelPollTimer) clearInterval(modelPollTimer);
        modelLastLogCount = 0;
        updateLogBox.innerText = '';
        updateLogBox.style.display = 'block';
        checkUpdateBtn.disabled = true;
        runUpdateBtn.disabled = true;
        if (updateYtDlpBtn) updateYtDlpBtn.disabled = true;
        updateModelsBtn.disabled = true;
        modelPollTimer = setInterval(async () => {
            try {
                const r = await fetch('/api/system/models/status');
                const d = await r.json();
                if (d.log && d.log.length > modelLastLogCount) {
                    const fresh = d.log.slice(modelLastLogCount);
                    modelLastLogCount = d.log.length;
                    updateLogBox.innerText += fresh.join('\n') + '\n';
                    updateLogBox.scrollTop = updateLogBox.scrollHeight;
                }
                if (!d.running) {
                    clearInterval(modelPollTimer);
                    modelPollTimer = null;
                    checkUpdateBtn.disabled = false;
                    runUpdateBtn.disabled = outdatedPackages.length === 0;
                    if (updateYtDlpBtn) updateYtDlpBtn.disabled = false;
                    updateModelsBtn.disabled = false;
                    updateResultBox.style.display = 'block';
                    updateResultBox.innerHTML = d.phase === 'done'
                        ? '<span style="color:var(--success);font-weight:700;">✔ Model AI berhasil diupdate — server restart otomatis, lalu tekan F5.</span>'
                        : '<span style="color:var(--danger);font-weight:700;">✖ Update model gagal — lihat log.</span>';
                    refreshModelInfo();
                }
            } catch (e) {}
        }, 1000);
    }

    if (updateModelsBtn) {
        updateModelsBtn.addEventListener('click', async () => {
            if (!confirm('Perbarui model AI secara incremental?\n\n• Hanya file model yang berubah yang diunduh ulang\n• File lama tetap utuh bila unduhan gagal\n• Setelah selesai tekan F5 untuk memuat model baru')) return;
            try {
                const r = await fetch('/api/system/models/update', { method: 'POST' });
                const d = await r.json();
                if (d.error) {
                    updateResultBox.style.display = 'block';
                    updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ ${escHtml(d.error)}</span>`;
                    return;
                }
                startModelUpdatePolling();
            } catch (e) {
                updateResultBox.style.display = 'block';
                updateResultBox.innerHTML = `<span style="color:var(--danger);">❌ Gagal memulai update model: ${escHtml(e.message)}</span>`;
            }
        });
    }

    refreshSystemInfo();
    refreshModelInfo();
})();

// ===== Link FAQ — aman untuk Electron (target=_blank tidak selalu didukung) =====
(function initFaqLink() {
    const faqLink = document.getElementById('faqLink');
    if (!faqLink) return;
    faqLink.addEventListener('click', (e) => {
        e.preventDefault();
        const url = faqLink.getAttribute('href');
        const isElectron = /Electron/i.test(navigator.userAgent) ||
            !!(window.process && window.process.versions && window.process.versions.electron);
        if (isElectron) {
            window.location.href = url;
        } else {
            window.open(url, '_blank');
        }
    });
})();

// ===== Memory Watchdog — deteksi kebocoran memori browser/tfjs =====
// Inferensi AI (COCO-SSD + face-api + MobileNet) berjalan terus-menerus dan
// diketahui bisa membocorkan tensor GPU/heap dalam sesi panjang. Watchdog ini
// memantau heap JS & jumlah tensor tiap 30 detik, memperingatkan user, dan
// memperlambat inferensi secara bertahap untuk mengurangi laju pertumbuhan.
(function initMemoryWatchdog() {
    let warnBar = null;
    function ensureWarnBar() {
        if (warnBar) return warnBar;
        warnBar = document.createElement('div');
        warnBar.style.cssText = 'position:fixed;bottom:14px;left:50%;transform:translateX(-50%);z-index:99999;' +
            'background:#7f1d1d;color:#fecaca;font-size:12.5px;font-weight:600;padding:10px 16px;border-radius:10px;' +
            'border:1px solid #ef4444;box-shadow:0 6px 24px rgba(0,0,0,.5);max-width:92vw;text-align:center;display:none;';
        document.body.appendChild(warnBar);
        return warnBar;
    }

    setInterval(() => {
        try {
            const mem = performance.memory;
            const heapMB = mem ? Math.round(mem.usedJSHeapSize / 1048576) : 0;
            let tensors = 0;
            if (typeof tf !== 'undefined' && tf.memory) {
                tensors = tf.memory().numTensors;
            }

            let level = 0;
            if (heapMB > 1900 || tensors > 12000) level = 2;
            else if (heapMB > 1200 || tensors > 6000) level = 1;
            memoryPressureLevel = level;

            if (level > 0) {
                const bar = ensureWarnBar();
                bar.style.display = 'block';
                bar.innerHTML = level === 2
                    ? `🚨 <b>MEMORI KRITIS</b> — heap ${heapMB} MB, ${tensors} tensor. Inferensi diperlambat. Segera tekan <b>F5</b> untuk mencegah browser freeze.`
                    : `⚠️ <b>Memori tinggi</b> — heap ${heapMB} MB, ${tensors} tensor. Pertimbangkan refresh (F5) bila sesi sudah sangat lama.`;
            } else if (warnBar) {
                warnBar.style.display = 'none';
            }
        } catch (e) {}
    }, 30000);
})();

// ===== Daur ulang iframe face-engine tiap 45 menit (saat idle) =====
// Face-api di iframe menumpuk tensor tfjs sendiri yang tidak terjangkau watchdog
// parent. Reload iframe membebaskan memori itu. Hanya dilakukan saat tidak ada
// sumber aktif & tidak sedang memproses frame, agar inferensi tidak terputus.
setInterval(() => {
    try {
        if (document.hidden) return;
        if (isProcessingFrame) return;
        if (activeStream || (video && (video.srcObject || video.src))) return;
        const frame = activeFaceEngineFrame();
        if (frame && frame.contentWindow) {
            frame.contentWindow.location.reload();
        }
    } catch (e) {}
}, 45 * 60 * 1000);
