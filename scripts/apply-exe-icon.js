// Pasang icon + metadata ke exe hasil build pkg.
// Jalankan: node scripts/apply-exe-icon.js [path-exe]
const path = require('path');
const fs = require('fs');
const { rcedit } = require('rcedit');

(async () => {
    const exePath = process.argv[2] || path.join(__dirname, '..', 'Sentinel-CCTV-AI.exe');
    const iconPath = path.join(__dirname, '..', 'build', 'icon.ico');

    if (!fs.existsSync(exePath)) {
        console.error(`Exe tidak ditemukan: ${exePath}`);
        console.error('Jalankan `npm run build` dulu.');
        process.exit(1);
    }
    if (!fs.existsSync(iconPath)) {
        console.error(`Icon tidak ditemukan: ${iconPath} — jalankan node tools/make-icon.js dulu.`);
        process.exit(1);
    }

    await rcedit(exePath, {
        icon: iconPath,
        'version-string': {
            ProductName: 'Sentinel CCTV AI',
            FileDescription: 'Sentinel CCTV AI - AI Camera Security & Recognition',
            CompanyName: 'Sentinel CCTV AI',
            LegalCopyright: 'Sentinel CCTV AI'
        },
        'file-version': '1.0.0.0',
        'product-version': '1.0.0.0'
    });
    console.log(`Icon & metadata diterapkan ke ${exePath}`);
})().catch(e => {
    console.error('Gagal apply icon:', e.message);
    process.exit(1);
});
