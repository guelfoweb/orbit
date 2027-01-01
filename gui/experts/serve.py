"""Serve the hash-verified Qwen4 Cyber Q3_K_M GGUF on loopback for both clients."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path, help='local path to the exact Cyber Q3_K_M GGUF')
    parser.add_argument('--root', type=Path, default=REPO / 'gui/.runtime/experts-cpu')
    parser.add_argument('--port', type=int, default=12120)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--ctx', type=int, default=8192)
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    model = args.model.expanduser().resolve()
    if not model.is_file() or args.threads < 1 or args.ctx < 1 or not 1 <= args.port <= 65535:
        parser.error('Provide a local model and valid CPU, port and context settings')
    if not (root/'src/orbit/native_llama/vendor/lib/liborbit-expert-map.so').is_file():
        parser.error('Build the expert backend with python3 gui/experts/install.py --build')
    try:
        # Keep performance cores available for the desktop if possible.
        cores = {}
        for cpu in os.sched_getaffinity(0):
            freq = Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq')
            cores.setdefault(int(freq.read_text()), []).append(cpu)
        for hz in sorted(cores, reverse=True):
            if hz <= .85*max(cores) and len(cores[hz]) >= args.threads:
                os.sched_setaffinity(0, sorted(cores[hz])[:args.threads])
                break
    except (AttributeError, OSError, ValueError):
        pass
    identity = REPO / 'qualification/fixtures/qwen4-35b-a3b-cyber-q3-k-m.json'
    argv = [sys.executable, '-P', str(root/'scripts/orbit_qualify_model.py'), '--serve',
            '--identity', str(identity), '--model', str(model), '--port', str(args.port),
            '--ctx', str(args.ctx), '--threads', str(args.threads),
            '--threads-batch', str(args.threads), '--batch', '256', '--ubatch', '128']
    env = dict(os.environ)
    for key in ('ORBIT_LOCAL_RUNTIME_ROOT', 'ORBIT_GUI_RUNTIME_ROOT', 'ORBIT_PRIVATE_MODEL_REGISTRY', 'PYTHONPATH'):
        env.pop(key, None)
    os.execve(sys.executable, argv, env)


if __name__ == '__main__':
    main()
