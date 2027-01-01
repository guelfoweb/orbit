"""Build the isolated Qwen4 CPU backend and install the Orbit expert observer."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT = REPO / 'gui/.runtime/experts-cpu'
PATCH = HERE / 'qwen4-cpu.patch'


def prepare(root):
    """Export tracked inputs only. Never patch the user's regular native family."""
    root.mkdir(parents=True, exist_ok=False)
    subprocess.run(['git', 'init', '-q'], cwd=root, check=True)
    names = subprocess.check_output(
        ['git', 'ls-files', '-z', '--', 'src/orbit', 'scripts/build_native.py',
         'scripts/orbit_qualify_model.py'], cwd=REPO)
    for name in names.split(b'\0'):
        if name:
            path = Path(os.fsdecode(name))
            (root/path).parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(REPO/path, root/path, follow_symlinks=False)
    subprocess.run(['git', 'apply', '--check', str(PATCH)], cwd=root, check=True)
    subprocess.run(['git', 'apply', str(PATCH)], cwd=root, check=True)


def check(root):
    subprocess.run(['git', 'apply', '--reverse', '--check', str(PATCH)], cwd=root, check=True)


def install(root):
    native = root / 'src/orbit/native_llama'
    family = native / 'vendor/families/mainline_support'
    headers = family / 'source/llama.cpp/ggml/include'
    if not (headers / 'ggml.h').is_file() or not (family / 'lib/libggml-base.so').is_file():
        raise SystemExit("Build the Qwen4 mainline-support family first")
    with tempfile.TemporaryDirectory(dir=native) as tmp:
        target = Path(tmp) / 'liborbit-expert-map.so'
        subprocess.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
                        '-pthread', '-I', str(headers), str(HERE/'expert_map.c'), '-L', str(family/'lib'),
                        '-lggml-base', '-Wl,-z,defs,-rpath,$ORIGIN/../families/mainline_support/lib',
                        '-o', str(target)], check=True)
        output = native / 'vendor/lib'
        output.mkdir(exist_ok=True)
        os.replace(target, output / target.name)
        for name in ('decode_ahead.py', 'expert_history.py', 'expert_residency.py', 'expert_modes.py',
                     'expert_map.py', 'load_pacing.py'):
            module = Path(tmp) / name
            shutil.copyfile(HERE / name, module)
            os.replace(module, native / name)
        profiles = native.parent / 'expert_profiles'
        profiles.mkdir(exist_ok=True)
        for source in (REPO / 'src/orbit/expert_profiles').iterdir():
            if source.suffix in ('.json', '.py'):
                staged = Path(tmp) / source.name
                shutil.copyfile(source, staged)
                os.replace(staged, profiles/source.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('research_root', nargs='?', type=Path, default=DEFAULT)
    parser.add_argument('--build', action='store_true', help='prepare a separate native checkout and build it')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    root = args.research_root.expanduser().resolve()
    if args.jobs < 1 or root == REPO:
        parser.error('Use a positive job count and a separate output directory')
    if not root.exists() and args.build:
        prepare(root)
    if not root.is_dir():
        parser.error('Run with --build to prepare the isolated backend')
    check(root)
    if args.build:
        subprocess.run([sys.executable, '-P', 'scripts/build_native.py', '--family',
                        'mainline-support', '--jobs', str(args.jobs)], cwd=root, check=True)
    install(root)
    print(f'Expert observer installed in {root}')
