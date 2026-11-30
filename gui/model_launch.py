"""Validated launch settings for a GUI-owned Orbit server."""
from dataclasses import dataclass, field
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import os
import stat
from importlib.util import find_spec


def available_threads() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def cgroup_memory_budget(
    membership: Path = Path("/proc/self/cgroup"), cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return the tightest Linux cgroup v2 memory budget inherited by the server."""
    try:
        entry = next((line[3:] for line in membership.read_text().splitlines()
                      if line.startswith("0::")), "")
    except OSError:
        return None
    group = Path(entry)
    if not group.is_absolute() or ".." in group.parts:
        return None
    relative = group.relative_to("/")
    limits = []
    for folder in (relative, *relative.parents):
        for name in ("memory.high", "memory.max"):
            try:
                value = (cgroup_root / folder / name).read_text().strip()
            except OSError:
                continue
            if value.isascii() and value.isdecimal():
                limits.append(int(value))
    return min(limits, default=None)


def cpu_model_memory_error(model: Path, budget: int) -> str | None:
    from orbit.native_llama.gguf_split import split_sibling_names

    try:
        model_bytes = sum(model.with_name(name).stat().st_size for name in split_sibling_names(model.name))
    except (OSError, ValueError):
        return None
    if model_bytes <= budget:
        return None
    return (f"This model's files total {model_bytes / 2**30:.1f} GiB. "
            f"The GUI server's memory budget is {budget / 2**30:.1f} GiB. "
            "Choose a smaller model for this server.")


def release_model_pages(model: Path) -> None:
    """Discard clean cached pages from the closed model's GGUF files."""
    from orbit.native_llama.gguf_split import split_sibling_names

    if not model.is_absolute() or model.suffix.lower() != ".gguf":
        return
    try:
        siblings = split_sibling_names(model.name)
    except ValueError:
        return
    for sibling in siblings:
        try:
            fd = os.open(model.with_name(sibling), os.O_RDONLY | os.O_NONBLOCK)
            try:
                if stat.S_ISREG(os.fstat(fd).st_mode):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, ValueError):
            continue


def steering_supported(model_id: str | None) -> bool:
    return model_id == "inkling2-mini-ud-iq1-s" and find_spec("orbit.native_llama.directional_steering") is not None


@dataclass(frozen=True)
class ModelLaunch:
    threads: int | None = None
    threads_batch: int | None = None
    repack: str | None = None
    direction_file: str | None = None
    direction_scale: float | None = None
    direction_sha256: str | None = None
    direction_component: str | None = None
    direction_bytes: bytes | None = field(default=None, repr=False, compare=False)
    lab_activation_digest: str | None = field(default=None, repr=False)

    @classmethod
    def parse(cls, payload, *, workdir: Path, model_id: str | None, accelerator: str):
        if not isinstance(payload, dict) or payload.keys() - {
            "threads", "threads_batch", "repack", "direction_file", "direction_scale",
        }:
            raise ValueError("Invalid model configuration.")
        if accelerator == "intel-gpu" and any(value is not None for value in payload.values()):
            raise ValueError("Intel GPU uses its own startup profile. Choose CPU to configure these options.")

        threads = payload.get("threads")
        threads_batch = payload.get("threads_batch")
        limit = available_threads()
        for label, value in (("Threads", threads), ("Batch threads", threads_batch)):
            if value is not None and (type(value) is not int or not 1 <= value <= limit):
                raise ValueError(f"{label} must be a whole number between 1 and {limit}.")
        repack = payload.get("repack")
        if repack not in (None, "auto", "on", "off"):
            raise ValueError("Choose a valid CPU weight repacking mode.")

        filename = payload.get("direction_file")
        scale = payload.get("direction_scale")
        if filename is None:
            if scale is not None:
                raise ValueError("Choose a direction file before setting its scale.")
            return cls(threads, threads_batch, repack)

        if model_id != "inkling2-mini-ud-iq1-s" or accelerator != "cpu":
            raise ValueError("Directional steering requires Inkling 2 Mini UD-IQ1_S on CPU.")
        if not isinstance(filename, str) or not filename.strip() or "\x00" in filename or len(filename) > 4096:
            raise ValueError("Enter the path to a local direction file.")
        if scale is not None and (type(scale) not in (int, float) or not -2 <= scale <= 2):
            raise ValueError("Steering scale must be a number between -2 and 2.")
        try:
            from orbit.native_llama.directional_steering import SteeringDirection, checked_scale
        except ImportError as exc:
            raise ValueError("This Orbit runtime does not support directional steering.") from exc
        try:
            path = (workdir / Path(filename.strip()).expanduser()).resolve(strict=True)
            if not path.is_file():
                raise ValueError("Choose a regular direction file.")
            direction = SteeringDirection.read(path)
            with path.open("rb") as stream:
                # Bound the extra read to the verified payload plus header.
                direction_bytes = stream.read(len(direction.payload) + 1024)
            if sha256(direction_bytes).hexdigest() != direction.sha256:
                raise ValueError("The direction file changed while it was being read. Try again.")
        except (OSError, RuntimeError) as exc:
            raise ValueError("The direction file could not be read. Check the path and permissions.") from exc
        return cls(threads, threads_batch, repack, str(path),
                   checked_scale(-0.5 if scale is None else scale),
                   direction.sha256, direction.component, direction_bytes)

    def payload(self) -> dict:
        return {key: getattr(self, key) for key in (
            "threads", "threads_batch", "repack", "direction_file", "direction_scale",
        )}

    def flags(self) -> list[str]:
        args = []
        for key, flag in (
            ("threads", "--threads"),
            ("threads_batch", "--threads-batch"),
            ("repack", "--repack"),
            ("direction_file", "--dir-steering-file"),
            ("direction_scale", "--dir-steering-scale"),
        ):
            value = getattr(self, key)
            if value is not None:
                # A negative scientific-notation value is parsed as a separate option by argparse.
                argument = format(Decimal(str(value)), "f") if key == "direction_scale" else str(value)
                args.extend((flag, argument))
        return args

    def matches(self, props: dict) -> bool:
        for name in ("threads", "threads_batch"):
            value = getattr(self, name)
            native = props.get(f"native_{name}")
            if value is not None and (props.get(name) != value or (native is not None and native != value)):
                return False
        if self.repack in ("on", "off") and props.get("cpu_repack") is not (self.repack == "on"):
            return False
        steering = props.get("directional_steering")
        if not self.direction_scale:
            return steering is None
        return isinstance(steering, dict) and (
            steering.get("direction_sha256"), steering.get("component"), steering.get("scale")
        ) == (self.direction_sha256, self.direction_component, self.direction_scale)
