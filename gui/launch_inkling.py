"""Start a managed GUI on the public Inkling profile or an existing local runtime."""
from pathlib import Path
import os
import sys

from runtime_bundle import ACTIVE_ROOT, verify


def main():
    configured = os.environ.get("ORBIT_LOCAL_RUNTIME_ROOT") or os.environ.get("ORBIT_GUI_RUNTIME_ROOT")
    local_root = Path(configured).expanduser() if configured else ACTIVE_ROOT
    model = "inkling2-mini-ud-q4-k-m"
    if configured or local_root.is_symlink():
        root = local_root.resolve(strict=True)
        verify(root)
        os.environ["ORBIT_GUI_RUNTIME_ROOT"] = str(root)
        model = "inkling2-mini-ud-iq2-xxs"
    import server
    return server.main(["--manage-server", "--model-id", model, *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
