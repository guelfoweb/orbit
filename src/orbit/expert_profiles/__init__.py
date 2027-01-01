"""Read-only, hash-bound seeds for the local expert cache."""
from hashlib import sha256
from importlib.resources import files
import json

CYBER = '93999a8a5ab2e1ba5fc159319ad97042a40f77a8e9c488d2e6412cb41df772c0'
SEEDS = {
    CYBER: ('qwen4-cyber-q3-k-m.json',
            'f7169d89ee5e7ad1564e54e178704af83194133ce059cf8094dd2984153e09a6'),
}
MODES = ('optimized', 'adaptive', 'custom')


def bundled(identity):
    """Never use a request or a model name as a path. Return a fresh copy."""
    if identity not in SEEDS:
        return None
    name, expected = SEEDS[identity]
    data = files(__package__).joinpath(name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Bundled expert profile checksum mismatch")
    profile = json.loads(data)
    if profile.get('artifact_set_sha256') != identity or profile.get('version') != 1:
        raise ValueError("Incompatible bundled expert profile")
    return profile
