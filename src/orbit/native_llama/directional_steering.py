"""Model-bound directional projection and paired activation capture for Inkling IQ1_S."""
from __future__ import annotations

import argparse
from array import array
from ctypes import POINTER, c_bool, c_char_p, c_double, c_float, c_size_t, c_void_p
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import sys

from .artifact_capabilities import artifact_sha256
from .lab_activations import SAMPLE_STRIDE, STAGES

MODEL_ID = "inkling2-mini-ud-iq1-s"
MODEL_SHA256 = "17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db"
COMPONENTS = ("ffn_out", "attn_out")
_HEADER = struct.Struct("<8s32sBII")
_MAGIC = b"ORBDIR1\0"
_MAX_LAYERS = 256
_MAX_WIDTH = 8192
_MAX_PROMPT_FILE_BYTES = 1024 * 1024


def checked_scale(value: float) -> float:
    if not isfinite(value) or abs(value) > 2:
        raise ValueError("directional steering scale must be finite and between -2 and 2")
    # Use the actual binary32 scale for enablement and diagnostics.
    return 0.0 if value == 0 else c_float(value).value


def verify_model(path: Path) -> None:
    actual = artifact_sha256(path)
    if actual != MODEL_SHA256:
        raise ValueError("directional steering requires the exact Inkling 2 Mini UD-IQ1_S GGUF")


def _float_array(data: bytes) -> array:
    result = array("f")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    return result


@dataclass(frozen=True)
class SteeringDirection:
    component: str
    layers: int
    width: int
    payload: bytes = field(repr=False)
    sha256: str

    @classmethod
    def read(cls, path: Path) -> SteeringDirection:
        with path.open("rb") as stream:
            header = stream.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("directional steering file has an incomplete header")
            magic, model_hash, component, layers, width = _HEADER.unpack(header)
            if magic != _MAGIC or model_hash.hex() != MODEL_SHA256 or component >= len(COMPONENTS):
                raise ValueError("directional steering file has an incompatible format, component or model")
            if not (0 < layers <= _MAX_LAYERS and 0 < width <= _MAX_WIDTH):
                raise ValueError("directional steering file has invalid dimensions")
            size = 4 * layers * width
            payload = stream.read(size + 1)
            if len(payload) != size:
                raise ValueError("directional steering file size does not match its dimensions")
        values = _float_array(payload)
        for offset in range(0, len(values), width):
            norm_squared = sum(value * value for value in values[offset:offset + width])
            if not isfinite(norm_squared) or abs(norm_squared - 1.0) > 1e-4:
                raise ValueError("directional steering file must contain finite unit vectors")
        return cls(COMPONENTS[component], layers, width, payload, sha256(header + payload).hexdigest())


class NativeDirectionalSteering:
    """Keeps the native scheduler callback alive for the lifetime of its context."""

    def __init__(self, bridge, model, direction: SteeringDirection | None, component: str, scale: float):
        self.bridge = bridge
        self.state = None
        exports = {
            "create": ([c_void_p, c_char_p, POINTER(c_float), c_size_t, c_size_t, c_float], c_void_p),
            "callback": ([], c_void_p),
            "free": ([c_void_p], None),
            "begin": ([c_void_p], None),
            "check": ([c_void_p, c_size_t], c_char_p),
            "width": ([c_void_p], c_size_t),
            "capture": ([c_void_p, POINTER(c_float), c_size_t], c_size_t),
        }
        for name, (args, result) in exports.items():
            symbol = getattr(bridge, f"orbit_direction_{name}", None)
            if symbol is None:
                raise RuntimeError("directional steering requires a rebuilt mainline-support bridge")
            symbol.argtypes = args
            symbol.restype = result

        values = _float_array(direction.payload) if direction else ()
        buffer = (c_float * len(values))(*values) if direction else None
        self.state = bridge.orbit_direction_create(model, component.encode(), buffer, len(values), direction.width if direction else 0, scale)
        if not self.state:
            raise ValueError("directional steering does not match the loaded native graph")
        self._arm_sample = getattr(bridge, "orbit_direction_arm_sample", None)
        self._read_sample = getattr(bridge, "orbit_direction_read_sample", None)
        if self._arm_sample is not None and self._read_sample is not None:
            self._arm_sample.argtypes, self._arm_sample.restype = [c_void_p], c_bool
            self._read_sample.argtypes = [c_void_p, POINTER(c_double), c_size_t]
            self._read_sample.restype = c_size_t
        else:
            self._arm_sample = self._read_sample = None

    def install(self, params) -> None:
        params.cb_eval = self.bridge.orbit_direction_callback()
        params.cb_eval_user_data = self.state

    def begin(self) -> None:
        self.bridge.orbit_direction_begin(self.state)

    def arm_sample(self) -> bool:
        return bool(self._arm_sample is not None and self._arm_sample(self.state))

    def sample(self) -> list[list[float]] | None:
        if self._read_sample is None:
            return None
        output = (c_double * (STAGES * SAMPLE_STRIDE))()
        if self._read_sample(self.state, output, len(output)) != len(output):
            return None
        return [output[start:start + SAMPLE_STRIDE] for start in range(0, len(output), SAMPLE_STRIDE)]

    def check(self, tokens: int) -> None:
        error = self.bridge.orbit_direction_check(self.state, tokens)
        if error is not None:
            raise RuntimeError(f"directional steering: {error.decode()}")

    def shape(self) -> tuple[int, int]:
        width = self.bridge.orbit_direction_width(self.state)
        count = self.bridge.orbit_direction_capture(self.state, None, 0)
        return count // width, width

    def captured(self) -> array:
        count = self.bridge.orbit_direction_capture(self.state, None, 0)
        if not count:
            raise RuntimeError("directional steering capture is unavailable")
        output = (c_float * count)()
        self.bridge.orbit_direction_capture(self.state, output, count)
        return array("f", output)

    def close(self) -> None:
        if self.state:
            self.bridge.orbit_direction_free(self.state)
            self.state = None


def build_bank(component: str, layers: int, width: int, difference: list[float]) -> bytes:
    if len(difference) != layers * width:
        raise ValueError("activation difference has an unexpected shape")
    values = array("f")
    for offset in range(0, len(difference), width):
        row = difference[offset:offset + width]
        norm = sqrt(sum(value * value for value in row))
        if not isfinite(norm) or norm <= 1e-12:
            raise ValueError("paired prompts did not produce a usable direction in every layer")
        values.extend(value / norm for value in row)
    if sys.byteorder != "little":
        values.byteswap()
    header = _HEADER.pack(_MAGIC, bytes.fromhex(MODEL_SHA256), COMPONENTS.index(component), layers, width)
    return header + values.tobytes()


def _read_prompts(path: Path) -> list[str]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_PROMPT_FILE_BYTES + 1)
    if len(data) > _MAX_PROMPT_FILE_BYTES:
        raise ValueError("each prompt file must be at most 1 MiB")
    prompts = [line.strip() for line in data.decode("utf-8").splitlines() if line.strip()]
    if not 1 <= len(prompts) <= 256:
        raise ValueError("provide between 1 and 256 non-empty prompts per file")
    return prompts


def main(argv: list[str] | None = None) -> int:
    from .client import NativeClientConfig, NativeLlamaClient
    from .paths import resolve_paths

    parser = argparse.ArgumentParser(prog="orbit build-direction", description=__doc__)
    parser.add_argument("--target-prompts", type=Path, required=True, help="One target prompt per line.")
    parser.add_argument("--contrast-prompts", type=Path, required=True, help="One matching contrast per line.")
    parser.add_argument("--out", type=Path, required=True, help="New direction file.")
    parser.add_argument("--models-dir", type=Path)
    parser.add_argument("--component", choices=COMPONENTS, default="ffn_out")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        target = _read_prompts(args.target_prompts)
        contrast = _read_prompts(args.contrast_prompts)
        if len(target) != len(contrast):
            raise ValueError("target and contrast files must contain the same number of prompts")
        if args.threads < 1:
            raise ValueError("threads must be positive")
        if args.out.exists():
            raise ValueError("output direction file already exists")
        paths = resolve_paths(model_id=MODEL_ID, models_dir=args.models_dir)
        client = NativeLlamaClient(paths, NativeClientConfig(
            context_tokens=512, batch_size=256, ubatch_size=128,
            threads=args.threads, threads_batch=args.threads,
            directional_steering_capture=args.component, use_extra_bufts=False,
        ))
        try:
            client.set_quiet_logging()
            client.load()
            layers, width = client.directional_steering_shape()
            total = [0.0] * (layers * width)
            for index, (positive, negative) in enumerate(zip(target, contrast), 1):
                good = client.capture_directional_activations(positive)
                bad = client.capture_directional_activations(negative)
                for i, (target_value, contrast_value) in enumerate(zip(good, bad, strict=True)):
                    total[i] += target_value - contrast_value
                print(f"Captured pair {index}/{len(target)}", file=sys.stderr, flush=True)
            bank = build_bank(args.component, layers, width, total)
            # Publish only a complete bank and refuse concurrent overwrites.
            with NamedTemporaryFile(dir=args.out.parent) as output:
                output.write(bank)
                output.flush()
                args.out.hardlink_to(output.name)
        finally:
            client.close()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out} ({layers} stages × {width}, {args.component})")
    return 0
