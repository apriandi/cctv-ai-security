// Menghentikan instance server AI CCTV yang sedang berjalan.
// Cara pakai:  npm run stop        (atau: node stop-server.js)
const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const BASE_DIR = __dirname;
const PID_FILE = path.join(BASE_DIR, 'server.pid');
const PORT = parseInt(process.env.PORT, 10) || 3000;

function killPid(pid, label) {
    try {
        process.kill(pid, 'SIGTERM');
        console.log(`✔ Server dihentikan (PID ${pid}${label ? ', ' + label : ''}).`);
        return true;
    } catch (e) {
        if (e.code === 'ESRCH') {
            console.log(`ℹ Proses PID ${pid} sudah tidak berjalan.`);
            return false;
        }
        // Windows sering butuh force kill
        try {
            execSync(`taskkill /PID ${pid} /F`, { stdio: 'ignore' });
            console.log(`✔ Server dihentikan paksa (PID ${pid}).`);
            return true;
        } catch (e2) {
            console.error(`✖ Gagal menghentikan PID ${pid}: ${e2.message}`);
            return false;
        }
    }
}

function findPidByPort(port) {
    try {
        const out = execSync('netstat -ano', { encoding: 'utf8' });
        const lines = out.split(/\r?\n/);
        for (const line of lines) {
            // TCP  0.0.0.0:3000  0.0.0.0:0  LISTENING  12345
            const m = line.trim().match(/^TCP\s+\S+:(\d+)\s+\S+\s+LISTENING\s+(\d+)$/i);
            if (m && parseInt(m[1], 10) === port) return parseInt(m[2], 10);
        }
    } catch (e) {}
    return null;
}

let killed = false;

// 1) Dari file PID yang ditulis server saat start
if (fs.existsSync(PID_FILE)) {
    const pid = parseInt(fs.readFileSync(PID_FILE, 'utf8').trim(), 10);
    if (pid) killed = killPid(pid, 'dari server.pid');
    try { fs.unlinkSync(PID_FILE); } catch (e) {}
}

// 2) Fallback: cari PID yang listen di port (termasuk instance lama tanpa server.pid)
if (!killed) {
    const pid = findPidByPort(PORT);
    if (pid) {
        killed = killPid(pid, `port ${PORT}`);
    }
}

if (!killed) {
    console.log(`ℹ Tidak ada server yang berjalan di port ${PORT}.`);
}
