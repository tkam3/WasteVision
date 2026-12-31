"""Choose the bundled GPU or original CPU interpreter, then run the local UI."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent


def choose_runtime(root, *, force_cpu=False, runner=None):
    root = Path(root)
    cpu = root / 'runtime/python.exe'
    gpu = root / 'runtime-gpu/python.exe'
    if not cpu.is_file():
        raise FileNotFoundError('The complete portable CPU runtime is required.')
    if force_cpu:
        return cpu, 'cpu', 'CPU mode selected'
    if not gpu.is_file():
        return cpu, 'cpu', 'Optional GPU runtime is unavailable'
    environment = os.environ.copy()
    environment.update(PYTHONHOME='', PYTHONPATH='', PYTHONNOUSERSITE='1',
                       PYTHONUTF8='1', WV_FORCE_CPU='0')
    run_probe = runner or subprocess.run
    try:
        result = run_probe([str(gpu), '-B', str(root / 'app/gpu_probe.py')],
            cwd=str(root), env=environment, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding='utf-8', errors='replace', timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        value = json.loads(result.stdout.strip()) if result.returncode == 0 else {}
        if not isinstance(value, dict):
            return cpu, 'cpu', 'Optional GPU check returned an invalid result; using CPU'
        reason = value.get('reason')
        reason = reason[:240] if isinstance(reason, str) and reason else 'Optional GPU check failed'
        if value.get('available') is True and value.get('device') == 'cuda:0':
            return gpu, 'cuda:0', reason
        return cpu, 'cpu', reason
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return cpu, 'cpu', 'Optional GPU check unavailable; using CPU'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true', help='Use the original CPU runtime without any CUDA probe.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    options = parser.parse_args()
    interpreter, device, reason = choose_runtime(ROOT,
        force_cpu=options.cpu or os.environ.get('WV_FORCE_CPU') == '1')
    environment = os.environ.copy()
    environment.update(PYTHONHOME='', PYTHONPATH='', PYTHONNOUSERSITE='1', PYTHONUTF8='1',
        WV_DEVICE=device, WV_TRAIN_DEVICE=device, WV_FORCE_CPU='1' if device == 'cpu' else '0',
        WV_RUNTIME_REASON=reason)
    command = [str(interpreter), '-u', '-B', str(ROOT / 'app/server.py'), '--port', str(options.port)]
    if options.no_browser:
        command.append('--no-browser')
    print('Local compute: ' + ('NVIDIA GPU' if device != 'cpu' else 'CPU') + '. ' + reason, flush=True)
    process = subprocess.Popen(command, cwd=str(ROOT), env=environment)
    try:
        return process.wait()
    except KeyboardInterrupt:
        # The server shares this visible console and receives the same Ctrl+C.
        # Let it close its owned training/evaluation child before terminating.
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
