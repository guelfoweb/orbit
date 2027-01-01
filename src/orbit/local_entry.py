"""Select the verified local deployment before importing the Orbit client."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys


def main() -> int:
    if sys.argv[1:2] == ["experts"]:
        from orbit.expert_profiles.cli import main as expert_main
        return expert_main(sys.argv[2:])
    gui = Path(__file__).resolve().parents[2] / "gui"
    configured = os.environ.get("ORBIT_LOCAL_RUNTIME_ROOT")
    active = Path(configured).expanduser() if configured else gui / ".runtime" / "shared-current"
    if not configured and not active.is_symlink():
        from orbit.terminal.cli import main as cli_main

        return cli_main()

    try:
        spec = spec_from_file_location("_orbit_local_runtime_bundle", gui / "runtime_bundle.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("runtime bundle loader unavailable")
        bundle = module_from_spec(spec)
        spec.loader.exec_module(bundle)
        root = active.resolve(strict=True)
        manifest = bundle.verify(root)
    except (RuntimeError, OSError) as exc:
        print(f"error: cannot open the shared Orbit runtime: {exc}", file=sys.stderr)
        return 1
    env = dict(os.environ)
    env.update(bundle.runtime_environment(root, manifest))
    source = str(root / "src")
    env["PYTHONPATH"] = os.pathsep.join(path for path in (source, env.get("PYTHONPATH")) if path)
    os.execve(sys.executable, [sys.executable, "-P", "-m", "orbit.terminal.cli", *sys.argv[1:]], env)
