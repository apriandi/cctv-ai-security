const fs = require('fs');
const path = require('path');
const https = require('https');

const MODELS_DIR = path.join(__dirname, 'public', 'models');

// 1. Model face-api.js (TinyFaceDetector cepat + SSD + Landmark + Recognition)
const FACE_API_MIRRORS = [
    'https://raw.githubusercontent.com/justadudewhohacks/face-api.js/master/weights',
    'https://cdn.jsdelivr.net/gh/justadudewhohacks/face-api.js@master/weights'
];

const FACE_API_FILES = [
    'tiny_face_detector_model-weights_manifest.json',
    'tiny_face_detector_model-shard1',
    'ssd_mobilenetv1_model-weights_manifest.json',
    'ssd_mobilenetv1_model-shard1',
    'ssd_mobilenetv1_model-shard2',
    'face_landmark_68_model-weights_manifest.json',
    'face_landmark_68_model-shard1',
    'face_recognition_model-weights_manifest.json',
    'face_recognition_model-shard1',
    'face_recognition_model-shard2'
];

// 2. Model TensorFlow.js (COCO-SSD & MobileNet v2)
const TF_MODELS = [
    {
        name: 'COCO-SSD (Deteksi Orang, Hewan, Kendaraan)',
        baseUrls: [
            'https://storage.googleapis.com/tfjs-models/savedmodel/ssdlite_mobilenet_v2'
        ],
        targetDir: path.join(MODELS_DIR, 'coco-ssd')
    },
    {
        name: 'MobileNet v2 (Pengenalan Benda & Kurir)',
        baseUrls: [
            'https://storage.googleapis.com/tfhub-modules/google/tfjs-model/imagenet/mobilenet_v2_100_224/classification/3/default/1'
        ],
        targetDir: path.join(MODELS_DIR, 'mobilenet')
    }
];

// 3. Model InsightFace ArcFace (ONNX) — engine wajah alternatif, opsional.
// buffalo_s: SCRFD det_500m (deteksi) + w600k_mbf (recognition 512-d).
// Sumber: mirror HuggingFace deepghs/insightface (weights MIT, non-komersial).
const ARCFACE_BASE = 'https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s';
const ARCFACE_DIR = path.join(MODELS_DIR, 'arcface');
const ARCFACE_FILES = [
    { file: 'det_500m.onnx', urls: [`${ARCFACE_BASE}/det_500m.onnx`] },
    { file: 'w600k_mbf.onnx', urls: [`${ARCFACE_BASE}/w600k_mbf.onnx`] }
];

function downloadFile(url, destPath, redirectCount = 0, expectedSize = null, validateJson = false) {
    return new Promise((resolve, reject) => {
        if (redirectCount > 5) {
            return reject(new Error(`Terlalu banyak redirect saat mengunduh ${url}`));
        }

        const dir = path.dirname(destPath);
        if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });

        const tmpPath = `${destPath}.tmp`;
        const options = {
            headers: { 'User-Agent': 'Mozilla/5.0 (Node.js AI-Security-Setup)' },
            timeout: 30000
        };

        const req = https.get(url, options, (res) => {
            if ([301, 302, 307, 308].includes(res.statusCode) && res.headers.location) {
                res.resume();
                const nextUrl = new URL(res.headers.location, url).toString();
                return resolve(downloadFile(nextUrl, destPath, redirectCount + 1, expectedSize, validateJson));
            }

            if (res.statusCode !== 200) {
                res.resume();
                return reject(new Error(`HTTP ${res.statusCode} saat mengunduh ${url}`));
            }

            const fileStream = fs.createWriteStream(tmpPath);
            res.pipe(fileStream);

            fileStream.on('finish', () => {
                fileStream.close(() => {
                    try {
                        if (expectedSize != null) {
                            const actualSize = fs.statSync(tmpPath).size;
                            if (actualSize !== expectedSize) {
                                throw new Error(`Ukuran file tidak cocok (harapkan ${expectedSize} byte, dapat ${actualSize} byte)`);
                            }
                        }
                        if (validateJson) {
                            JSON.parse(fs.readFileSync(tmpPath, 'utf8'));
                        }
                        fs.renameSync(tmpPath, destPath);
                        resolve();
                    } catch (err) {
                        if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
                        reject(err);
                    }
                });
            });

            fileStream.on('error', (err) => {
                if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
                reject(err);
            });
        });

        req.on('timeout', () => {
            req.destroy();
            if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
            reject(new Error(`Timeout (30 detik) saat mengunduh ${url}`));
        });

        req.on('error', (err) => {
            if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
            reject(err);
        });
    });
}

async function downloadWithFallback(urls, destPath, expectedSize = null, validateJson = false) {
    let lastError = null;
    for (const url of urls) {
        try {
            await downloadFile(url, destPath, 0, expectedSize, validateJson);
            return;
        } catch (err) {
            lastError = err;
        }
    }
    throw lastError || new Error(`Gagal mengunduh ke ${destPath}`);
}

function isValidJsonFile(filePath) {
    if (!fs.existsSync(filePath) || fs.statSync(filePath).size === 0) return false;
    try {
        JSON.parse(fs.readFileSync(filePath, 'utf8'));
        return true;
    } catch (e) {
        fs.unlinkSync(filePath);
        return false;
    }
}

async function downloadTfGraphModel(modelCfg, force = false) {
    const modelJsonPath = path.join(modelCfg.targetDir, 'model.json');
    const jsonUrls = modelCfg.baseUrls.map((base) => `${base}/model.json`);

    if (force || !isValidJsonFile(modelJsonPath)) {
        process.stdout.write(`[AI Setup] Mengunduh ${modelCfg.name} (model.json)... `);
        try {
            await downloadWithFallback(jsonUrls, modelJsonPath);
            console.log('SELESAI');
        } catch (err) {
            if (force && isValidJsonFile(modelJsonPath)) {
                console.log(`GAGAL (model.json lama dipakai): ${err.message}`);
            } else {
                throw err;
            }
        }
    }

    const manifest = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8'));
    const shardPaths = [];
    if (Array.isArray(manifest.weightsManifest)) {
        for (const group of manifest.weightsManifest) {
            if (Array.isArray(group.paths)) {
                shardPaths.push(...group.paths);
            }
        }
    }

    for (const shard of shardPaths) {
        const shardDest = path.join(modelCfg.targetDir, shard);
        if (!force && fs.existsSync(shardDest) && fs.statSync(shardDest).size > 0) {
            continue;
        }
        const shardUrls = modelCfg.baseUrls.map((base) => `${base}/${shard}`);
        process.stdout.write(`[AI Setup] Mengunduh ${path.basename(modelCfg.targetDir)}/${shard}... `);
        try {
            await downloadWithFallback(shardUrls, shardDest);
            console.log('SELESAI');
        } catch (err) {
            if (force && fs.existsSync(shardDest) && fs.statSync(shardDest).size > 0) {
                console.log(`GAGAL (shard lama dipakai): ${err.message}`);
            } else {
                throw err;
            }
        }
    }
}


// ===== Incremental update: bandingkan ETag/Last-Modified/size remote vs lokal =====
const MODELS_META_FILE = path.join(MODELS_DIR, '.update_meta.json');

function loadModelsMeta() {
    try {
        if (fs.existsSync(MODELS_META_FILE)) return JSON.parse(fs.readFileSync(MODELS_META_FILE, 'utf8'));
    } catch (e) {}
    return {};
}
function saveModelsMeta(meta) {
    try { fs.writeFileSync(MODELS_META_FILE, JSON.stringify(meta, null, 2)); } catch (e) {}
}

// HTTP HEAD dengan follow redirect — kembalikan {size, tag} atau null.
// Bila HEAD ditolak server (403/405), fallback ke GET Range bytes=0-0.
function remoteHead(url, redirectCount = 0, useGet = false) {
    return new Promise((resolve) => {
        if (redirectCount > 5) return resolve(null);
        const method = useGet ? 'GET' : 'HEAD';
        const headers = { 'User-Agent': 'Mozilla/5.0 (Node.js AI-Security-Setup)' };
        if (useGet) headers['Range'] = 'bytes=0-0';
        const req = https.request(url, {
            method,
            headers,
            timeout: 20000
        }, (res) => {
            if ([301, 302, 307, 308].includes(res.statusCode) && res.headers.location) {
                res.resume();
                return resolve(remoteHead(new URL(res.headers.location, url).toString(), redirectCount + 1, useGet));
            }

            if (!useGet) {
                res.resume();
                if (res.statusCode !== 200) {
                    // HEAD tidak didukung/ditolak — coba GET range kecil
                    return resolve(remoteHead(url, 0, true));
                }
                return resolve({
                    size: parseInt(res.headers['content-length'] || '0', 10) || null,
                    tag: res.headers['etag'] || res.headers['last-modified'] || null
                });
            }

            // GET range: terima 200 atau 206
            res.resume();
            if (res.statusCode !== 200 && res.statusCode !== 206) return resolve(null);
            let size = parseInt(res.headers['content-length'] || '0', 10) || null;
            const cr = res.headers['content-range']; // mis. "bytes 0-0/12345"
            if (cr) {
                const m = cr.match(/\/\s*(\d+)\s*$/);
                if (m) size = parseInt(m[1], 10);
            }
            resolve({
                size,
                tag: res.headers['etag'] || res.headers['last-modified'] || null
            });
        });
        req.on('timeout', () => { req.destroy(); resolve(null); });
        req.on('error', () => resolve(null));
        req.end();
    });
}

async function headWithFallback(urls) {
    for (const url of urls) {
        const h = await remoteHead(url);
        if (h) return h;
    }
    return null;
}

// Update incremental: hanya unduh file yang metadata remote-nya berubah.
// File lama tidak pernah tertimpa setengah — downloadFile sudah atomic (tmp+rename).
async function updateModels() {
    const meta = loadModelsMeta();
    const updated = [];
    const skipped = [];
    const failed = [];

    const maybeUpdate = async (relKey, destPath, urls, label) => {
        const localExists = fs.existsSync(destPath) && fs.statSync(destPath).size > 0;
        const localSize = localExists ? fs.statSync(destPath).size : 0;
        const head = await headWithFallback(urls);

        if (!head) {
            if (localExists) {
                // Remote tidak bisa dicek (HEAD tidak didukung) — pakai file lokal yang ada.
                skipped.push(`${label} (remote tidak dapat dicek)`);
                return false;
            }
            // File belum ada — coba unduh tanpa metadata ukuran.
            process.stdout.write(`[AI Update] Mengunduh ${label} (remote tidak dapat dicek)... `);
            try {
                await downloadWithFallback(urls, destPath, null, destPath.endsWith('.json'));
                meta[relKey] = { size: fs.statSync(destPath).size, tag: null };
                updated.push(label);
                console.log('SELESAI');
                return true;
            } catch (err) {
                failed.push(`${label} (${err.message})`);
                console.log('GAGAL');
                return false;
            }
        }

        const prev = meta[relKey];
        const unchanged = prev && prev.size === head.size && prev.tag === head.tag && localExists;
        if (unchanged) { skipped.push(label); return false; }

        // Meta belum ada (mis. update pertama setelah fitur ini dipasang):
        // bila ukuran file lokal sama dengan remote, anggap sudah terbaru agar tidak download ulang.
        if (!prev && localExists && head.size != null && head.size === localSize) {
            meta[relKey] = { size: head.size, tag: head.tag };
            skipped.push(label);
            return false;
        }

        process.stdout.write(`[AI Update] Mengunduh ${label}... `);
        try {
            const validateJson = destPath.endsWith('.json');
            await downloadWithFallback(urls, destPath, head.size, validateJson);
            meta[relKey] = { size: head.size, tag: head.tag };
            updated.push(label);
            console.log('SELESAI');
            return true;
        } catch (err) {
            // File lama tetap utuh (atomic) — laporkan tapi lanjut
            failed.push(`${label} (${err.message})`);
            console.log('GAGAL (file lama dipakai)');
            return false;
        }
    };

    // 1) File face-api
    for (const fileName of FACE_API_FILES) {
        const relKey = `face-api/${fileName}`;
        const destPath = path.join(MODELS_DIR, fileName);
        const urls = FACE_API_MIRRORS.map((base) => `${base}/${fileName}`);
        await maybeUpdate(relKey, destPath, urls, relKey);
    }

    // 2) Model TF (COCO-SSD & MobileNet): cek model.json dulu, lalu tiap shard
    for (const tfModel of TF_MODELS) {
        const modelName = path.basename(tfModel.targetDir);
        const modelJsonPath = path.join(tfModel.targetDir, 'model.json');
        const jsonUrls = tfModel.baseUrls.map((base) => `${base}/model.json`);
        const jsonChanged = await maybeUpdate(
            `${modelName}/model.json`, modelJsonPath, jsonUrls, `${modelName}/model.json`
        );

        // Baca manifest (baru bila berubah, lama bila tidak) untuk daftar shard
        let manifest = null;
        if (isValidJsonFile(modelJsonPath)) {
            try { manifest = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8')); } catch (e) {}
        }
        if (!manifest) continue; // manifest lama tidak terbaca — lewati model ini

        const shardPaths = [];
        if (Array.isArray(manifest.weightsManifest)) {
            for (const group of manifest.weightsManifest) {
                if (Array.isArray(group.paths)) shardPaths.push(...group.paths);
            }
        }
        for (const shard of shardPaths) {
            const relKey = `${modelName}/${shard}`;
            const destPath = path.join(tfModel.targetDir, shard);
            const urls = tfModel.baseUrls.map((base) => `${base}/${shard}`);
            await maybeUpdate(relKey, destPath, urls, relKey);
        }
        void jsonChanged;
    }

    // 3) Model ArcFace (opsional — hanya diunduh bila belum ada; tidak wajib)
    for (const af of ARCFACE_FILES) {
        const relKey = `arcface/${af.file}`;
        const destPath = path.join(ARCFACE_DIR, af.file);
        await maybeUpdate(relKey, destPath, af.urls, relKey);
    }

    saveModelsMeta(meta);

    // Verifikasi integritas model setelah update — pastikan tidak ada file wajib yang rusak/hilang
    const verifyErrors = verifyModelsIntegrity();
    const verified = verifyErrors.length === 0;
    if (!verified) {
        console.log(`[AI Update] PERINGATAN: verifikasi gagal — ${verifyErrors.join('; ')}`);
        failed.push(...verifyErrors.map(e => `verifikasi: ${e}`));
    }

    console.log(`[AI Update] Selesai: ${updated.length} diperbarui, ${skipped.length} sudah terbaru, ${failed.length} gagal.`);
    return { updated: updated.length, skipped: skipped.length, failed, verified, errors: verifyErrors };
}

function verifyModelsIntegrity() {
    const errors = [];

    // 1) File face-api
    for (const fileName of FACE_API_FILES) {
        const filePath = path.join(MODELS_DIR, fileName);
        if (!fs.existsSync(filePath) || fs.statSync(filePath).size === 0) {
            errors.push(`face-api/${fileName} hilang atau kosong`);
            continue;
        }
        if (fileName.endsWith('.json')) {
            try { JSON.parse(fs.readFileSync(filePath, 'utf8')); }
            catch (e) { errors.push(`face-api/${fileName} JSON rusak: ${e.message}`); }
        }
    }

    // 2) Model TF (COCO-SSD & MobileNet)
    for (const tfModel of TF_MODELS) {
        const modelName = path.basename(tfModel.targetDir);
        const modelJsonPath = path.join(tfModel.targetDir, 'model.json');
        if (!isValidJsonFile(modelJsonPath)) {
            errors.push(`${modelName}/model.json tidak valid`);
            continue;
        }
        let manifest;
        try { manifest = JSON.parse(fs.readFileSync(modelJsonPath, 'utf8')); }
        catch (e) { errors.push(`${modelName}/model.json parse error: ${e.message}`); continue; }

        const shardPaths = [];
        if (Array.isArray(manifest.weightsManifest)) {
            for (const group of manifest.weightsManifest) {
                if (Array.isArray(group.paths)) shardPaths.push(...group.paths);
            }
        }
        for (const shard of shardPaths) {
            const shardPath = path.join(tfModel.targetDir, shard);
            if (!fs.existsSync(shardPath) || fs.statSync(shardPath).size === 0) {
                errors.push(`${modelName}/${shard} hilang atau kosong`);
            }
        }
    }

    // ArcFace opsional: hanya dianggap error bila unduhan parsial (satu file ada,
    // satunya tidak) — engine tidak bisa jalan dengan setengah model.
    const afPresent = ARCFACE_FILES.map(af => fs.existsSync(path.join(ARCFACE_DIR, af.file)) && fs.statSync(path.join(ARCFACE_DIR, af.file)).size > 0);
    if (afPresent.some(Boolean) && !afPresent.every(Boolean)) {
        errors.push('arcface/ model terunduh parsial (engine ArcFace nonaktif)');
    }

    return errors;
}

async function ensureModelsDownloaded(force = false) {
    if (!fs.existsSync(MODELS_DIR)) {
        fs.mkdirSync(MODELS_DIR, { recursive: true });
    }

    console.log('[AI Setup] Memeriksa kelengkapan seluruh model AI lokal...');

    for (const fileName of FACE_API_FILES) {
        const filePath = path.join(MODELS_DIR, fileName);
        if (!force) {
            if (fileName.endsWith('.json')) {
                if (isValidJsonFile(filePath)) continue;
            } else if (fs.existsSync(filePath) && fs.statSync(filePath).size > 0) {
                continue;
            }
        }

        const urls = FACE_API_MIRRORS.map((base) => `${base}/${fileName}`);
        process.stdout.write(`[AI Setup] Mengunduh face-api/${fileName}... `);
        try {
            await downloadWithFallback(urls, filePath);
            console.log('SELESAI');
        } catch (err) {
            if (force && fs.existsSync(filePath)) {
                console.log(`GAGAL (file lama dipakai): ${err.message}`);
            } else {
                throw err;
            }
        }
    }

    for (const tfModel of TF_MODELS) {
        await downloadTfGraphModel(tfModel, force);
    }

    // Model ArcFace opsional — unduh hanya bila belum ada (bukan syarat utama)
    for (const af of ARCFACE_FILES) {
        const destPath = path.join(ARCFACE_DIR, af.file);
        if (!force && fs.existsSync(destPath) && fs.statSync(destPath).size > 0) continue;
        process.stdout.write(`[AI Setup] Mengunduh arcface/${af.file} (opsional)... `);
        try {
            await downloadWithFallback(af.urls, destPath, null, false);
            console.log('SELESAI');
        } catch (err) {
            console.log(`GAGAL (opsional, engine ArcFace tidak aktif): ${err.message}`);
        }
    }

    console.log('[AI Setup] Semua model AI lokal (Face-API, COCO-SSD, MobileNet) siap 100% offline.');
}

if (require.main === module) {
    const arg = process.argv.includes('--force') ? 'force' : (process.argv.includes('--update') ? 'update' : 'check');
    const run = arg === 'force' ? ensureModelsDownloaded(true) : (arg === 'update' ? updateModels() : ensureModelsDownloaded(false));
    run.catch((err) => {
        console.error('\n[AI Setup] Gagal mengunduh model:', err.message);
        process.exit(1);
    });
}

module.exports = { ensureModelsDownloaded, updateModels, verifyModelsIntegrity };