"""Keep shipped, learned and hand-picked profiles independent for each GGUF."""
import json
import os
from pathlib import Path
import tempfile

from orbit.expert_profiles import MODES, bundled

PROFILE_LIMIT = 256 * 1024


def read_json(path):
    if path.is_symlink() or path.stat().st_size > PROFILE_LIMIT:
        raise ValueError("Invalid or oversized local expert profile")
    result = json.loads(path.read_bytes())
    if not isinstance(result, dict):
        raise ValueError("Invalid local expert profile")
    return result


def write_json(path, data):
    encoded = json.dumps(data, separators=(',', ':')).encode()
    if len(encoded) > PROFILE_LIMIT:
        raise ValueError("Expert profile too large")
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(encoded)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


class ModeStore:
    def __init__(self, identity):
        self.identity = identity
        root = Path.home() / '.orbit' / 'expert-profiles'
        # The original v1 file stays the source of truth for Custom.
        self.custom = root / (identity + '.json')
        self.adaptive = root / (identity + '.adaptive.json')
        self.choice = root / (identity + '.mode.json')
        self.problem = ''
        try:
            self.seed = bundled(identity)
        except (OSError, ValueError):
            self.seed = None
            self.problem = 'Orbit preset unavailable. Check the installed profile.'

    def modes(self):
        return list(MODES) if self.seed else ['custom']

    def selected(self):
        if self.choice.exists():
            choice = read_json(self.choice)
            if choice.get('artifact_set_sha256') != self.identity or choice.get('mode') not in self.modes():
                raise ValueError("Unavailable or invalid expert mode")
            return choice['mode']
        if self.seed and not self.custom.exists():
            return 'optimized'
        return 'custom'

    def load(self, mode):
        if mode not in self.modes():
            raise ValueError("This model has no matching Orbit preset")
        if mode == 'custom':
            return read_json(self.custom) if self.custom.exists() else None
        if mode == 'adaptive' and self.adaptive.exists():
            # Only scores may differ from the shipped preset. In particular
            # never take memory budgets or the pinned set from a learned file.
            learned = read_json(self.adaptive)
            if (learned.get('artifact_set_sha256') != self.identity
                    or learned.get('version') != 1):
                raise ValueError("Adaptive data does not match this model")
            return dict(self.seed, warm_scores=learned.get('warm_scores'))
        return self.seed

    def choose(self, mode):
        if mode not in self.modes():
            raise ValueError("Unsupported expert mode")
        if self.seed or self.choice.exists():
            write_json(self.choice, dict(artifact_set_sha256=self.identity, mode=mode))
