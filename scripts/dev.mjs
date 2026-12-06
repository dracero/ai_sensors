import { spawn } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const frontendDir = resolve(rootDir, 'frontend');

const isWin = process.platform === 'win32';

const backend = spawn(
  'uv',
  ['run', 'uvicorn', 'backend.app:app', '--host', '0.0.0.0', '--port', '8000'],
  { cwd: rootDir, stdio: 'inherit', shell: isWin }
);

const frontend = spawn(
  isWin ? 'npm.cmd' : 'npm',
  ['run', 'dev:astro'],
  { cwd: frontendDir, stdio: 'inherit', shell: isWin }
);

let shuttingDown = false;

function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  if (!backend.killed) backend.kill('SIGTERM');
  if (!frontend.killed) frontend.kill('SIGTERM');
  setTimeout(() => process.exit(code), 300);
}

process.on('SIGINT', () => shutdown(0));
process.on('SIGTERM', () => shutdown(0));

backend.on('exit', (code) => {
  if (!shuttingDown && code && code !== 0) shutdown(code);
});

frontend.on('exit', (code) => {
  if (!shuttingDown && code && code !== 0) shutdown(code);
});
