// Buat shortcut Desktop "Sentinel CCTV AI" dengan icon custom.
// Jalankan: node scripts/create-shortcut.js [path-exe]
const { execFileSync } = require('child_process');
const path = require('path');
const fs = require('fs');

const exePath = process.argv[2] || 'C:\\Users\\060099368\\Sentinel-CCTV-AI.exe';
const iconPath = path.join(__dirname, '..', 'build', 'icon.ico');

if (!fs.existsSync(exePath)) {
    console.error(`Exe tidak ditemukan: ${exePath}`);
    process.exit(1);
}
if (!fs.existsSync(iconPath)) {
    console.error(`Icon tidak ditemukan: ${iconPath} — jalankan node tools/make-icon.js dulu.`);
    process.exit(1);
}

const lnkPath = path.join(process.env.USERPROFILE || 'C:\\Users\\Public', 'Desktop', 'Sentinel CCTV AI.lnk');
const ps = [
    `$ws = New-Object -ComObject WScript.Shell`,
    `$sc = $ws.CreateShortcut('${lnkPath.replace(/'/g, "''")}')`,
    `$sc.TargetPath = '${exePath.replace(/'/g, "''")}'`,
    `$sc.WorkingDirectory = '${path.dirname(exePath).replace(/'/g, "''")}'`,
    `$sc.IconLocation = '${iconPath.replace(/'/g, "''")}'`,
    `$sc.Description = 'Sentinel CCTV AI - AI Camera Security & Recognition'`,
    `$sc.Save()`
].join('; ');

execFileSync('powershell', ['-NoProfile', '-Command', ps], { stdio: 'inherit' });
console.log(`Shortcut dibuat: ${lnkPath}`);
