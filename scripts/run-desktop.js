// Launcher desktop: pastikan ELECTRON_RUN_AS_NODE tidak aktif
// (env ini kadang ter-set global dan membuat Electron berjalan sebagai Node biasa).
const { spawn } = require('child_process');
const path = require('path');

const electronBin = require('electron'); // path ke electron.exe
const env = { ...process.env };
delete env.ELECTRON_RUN_AS_NODE;

const child = spawn(electronBin, ['.'], {
    cwd: path.join(__dirname, '..'),
    env,
    stdio: 'inherit'
});
child.on('close', (code) => process.exit(code ?? 0));
