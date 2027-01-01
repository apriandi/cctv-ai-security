// Generator icon aplikasi "Sentinel CCTV AI".
// Render pixel-level (SDF) -> PNG -> ICO. Tanpa dependency eksternal.
// Jalankan: node tools/make-icon.js
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const SIZE = 256;
const SS = 4; // supersampling
const R = SIZE * SS;

// ---------- CRC32 ----------
const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
        let c = n;
        for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
        t[n] = c >>> 0;
    }
    return t;
})();
function crc32(buf) {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
}

// ---------- PNG encoder ----------
function pngChunk(type, data) {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body));
    return Buffer.concat([len, body, crc]);
}
function encodePNG(rgba, w, h) {
    const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
    const ihdr = Buffer.alloc(13);
    ihdr.writeUInt32BE(w, 0);
    ihdr.writeUInt32BE(h, 4);
    ihdr[8] = 8;  // bit depth
    ihdr[9] = 6;  // color type RGBA
    const raw = Buffer.alloc((w * 4 + 1) * h);
    for (let y = 0; y < h; y++) {
        raw[y * (w * 4 + 1)] = 0; // filter none
        rgba.copy(raw, y * (w * 4 + 1) + 1, y * w * 4, (y + 1) * w * 4);
    }
    return Buffer.concat([
        sig,
        pngChunk('IHDR', ihdr),
        pngChunk('IDAT', zlib.deflateSync(raw, { level: 9 })),
        pngChunk('IEND', Buffer.alloc(0))
    ]);
}

// ---------- ICO wrapper (PNG-in-ICO, didukung Vista+) ----------
function encodeICO(pngBuf) {
    const header = Buffer.alloc(6);
    header.writeUInt16LE(0, 0);   // reserved
    header.writeUInt16LE(1, 2);   // type = icon
    header.writeUInt16LE(1, 4);   // count
    const entry = Buffer.alloc(16);
    entry[0] = 0;                 // width 256 -> 0
    entry[1] = 0;                 // height 256 -> 0
    entry[2] = 0;                 // palette
    entry[3] = 0;                 // reserved
    entry.writeUInt16LE(1, 4);    // planes
    entry.writeUInt16LE(32, 6);   // bpp
    entry.writeUInt32LE(pngBuf.length, 8);
    entry.writeUInt32LE(22, 12);  // offset = 6 + 16
    return Buffer.concat([header, entry, pngBuf]);
}

// ---------- Scene render ----------
// Palet: navy gelap + cyan "AI eye"
function lerp(a, b, t) { return a + (b - a) * t; }
function mix(c1, c2, t) {
    return [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)];
}
const C_BG_TOP = [8, 15, 32];
const C_BG_BOT = [21, 36, 64];
const C_RING = [34, 211, 238];   // cyan-400
const C_PUPIL = [4, 10, 24];
const C_HI = [224, 254, 255];

// SDF helpers
function sdEllipse(px, py, cx, cy, rx, ry) {
    const dx = (px - cx) / rx, dy = (py - cy) / ry;
    return (Math.sqrt(dx * dx + dy * dy) - 1) * Math.min(rx, ry);
}
function sdCircle(px, py, cx, cy, r) {
    return Math.hypot(px - cx, py - cy) - r;
}
function sdRoundBox(px, py, cx, cy, hw, hh, rad) {
    const qx = Math.abs(px - cx) - (hw - rad);
    const qy = Math.abs(py - cy) - (hh - rad);
    return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - rad;
}
function smoothstep(a, b, x) { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }

// Render supersampled
const img = new Float32Array(R * R * 4);
const cx = R / 2, cy = R / 2;
// Geometri mata (dalam koordinat supersample)
const eyeRx = R * 0.36, eyeRy = R * 0.17;
const eyeCx = cx, eyeCy = cy - R * 0.02;
const pupilR = R * 0.095;
const ringW = R * 0.028;         // tebal ring

for (let y = 0; y < R; y++) {
    for (let x = 0; x < R; x++) {
        const i = (y * R + x) * 4;
        const t = y / (R - 1);
        let col = mix(C_BG_TOP, C_BG_BOT, t);

        // Kilau radial halus di tengah-atas
        const gx = (x - cx) / R, gy = (y - cy * 0.7) / R;
        const glow = Math.max(0, 1 - Math.hypot(gx, gy) * 1.6) * 0.10;
        col = [Math.min(255, col[0] + glow * 255 * 0.4), Math.min(255, col[1] + glow * 255 * 0.5), Math.min(255, col[2] + glow * 255 * 0.7)];

        // Ring mata (almond): ellipse stroke
        const dEye = sdEllipse(x + 0.5, y + 0.5, eyeCx, eyeCy, eyeRx, eyeRy);
        const ringAlpha = 1 - smoothstep(-ringW / 2, ringW / 2, Math.abs(dEye));

        // Pupil
        const dPupil = sdCircle(x + 0.5, y + 0.5, eyeCx, eyeCy + eyeRy * 0.05, pupilR);
        const pupilAlpha = 1 - smoothstep(-1.5, 1.5, dPupil);

        // Highlight kecil di pupil
        const dHi = sdCircle(x + 0.5, y + 0.5, eyeCx - pupilR * 0.35, eyeCy + eyeRy * 0.05 - pupilR * 0.4, pupilR * 0.28);
        const hiAlpha = (1 - smoothstep(-1.5, 1.5, dHi)) * pupilAlpha;

        // Panel "circuit" tipis di bawah mata (aksen tech)
        const panelY = eyeCy + eyeRy + R * 0.05;
        const panelD = sdRoundBox(x + 0.5, y + 0.5, cx, panelY, R * 0.30, R * 0.045, R * 0.02);
        const panelAlpha = (1 - smoothstep(-1.5, 1.5, panelD)) * 0.55;

        // Komposit
        col = mix(col, C_RING, Math.min(1, ringAlpha * 0.95));
        col = mix(col, C_PUPIL, Math.min(1, pupilAlpha));
        col = mix(col, C_HI, hiAlpha * 0.9);
        col = mix(col, [56, 189, 248], panelAlpha * 0.8);

        img[i] = col[0]; img[i + 1] = col[1]; img[i + 2] = col[2]; img[i + 3] = 255;
    }
}

// Downsample SS -> SIZE
const out = Buffer.alloc(SIZE * SIZE * 4);
for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
        let r = 0, g = 0, b = 0, a = 0;
        for (let sy = 0; sy < SS; sy++) {
            for (let sx = 0; sx < SS; sx++) {
                const si = (((y * SS + sy) * R + (x * SS + sx)) * 4);
                r += img[si]; g += img[si + 1]; b += img[si + 2]; a += img[si + 3];
            }
        }
        const n = SS * SS;
        const di = (y * SIZE + x) * 4;
        out[di] = r / n; out[di + 1] = g / n; out[di + 2] = b / n; out[di + 3] = a / n;
    }
}

const png = encodePNG(out, SIZE, SIZE);
const outDir = path.join(__dirname, '..', 'build');
fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'icon.png'), png);
fs.writeFileSync(path.join(outDir, 'icon.ico'), encodeICO(png));
console.log('Icon dibuat: build/icon.png + build/icon.ico');
