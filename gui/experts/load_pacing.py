"""Cooperative pacing during the single-shard Qwen4 CPU integrity scan."""
from pathlib import Path
import time

MIB = 1024 * 1024


def package_sensor():
    for path in Path("/sys/class/thermal").glob("thermal_zone*/type"):
        try:
            if path.read_text().strip() == "x86_pkg_temp":
                return path.with_name("temp")
        except OSError:
            continue
    return None


class LoadPacer:
    """Limit bursts, without changing system or inference settings."""

    def __init__(self):
        self.sensor = package_sensor()
        self.paused = 0.0
        self._slow_until = 0.0
        self._next_pressure_check = 0.0
        self._busy = False

    def busy(self):
        """Check scheduler contention at most four times a second."""
        now = time.monotonic()
        if now >= self._next_pressure_check:
            self._next_pressure_check = now + 0.25
            try:
                first = Path("/proc/pressure/cpu").read_text().splitlines()[0]
                avg = float(dict(p.split("=") for p in first.split()[1:])["avg10"])
                self._busy = avg >= (4 if self._busy else 8)
            except (OSError, ValueError, IndexError, KeyError):
                self._busy = False
        return self._busy

    def temperature(self):
        if self.sensor is not None:
            try:
                value = int(self.sensor.read_text()) / 1000
                if 0 < value < 150:
                    return value
            except (OSError, ValueError):
                pass
        return None

    def ready(self, *, settle=False):
        temperature = self.temperature()
        if temperature is None:
            return None
        if temperature >= (60 if settle else 65):
            # Do not keep resuming at the threshold. Give other work on
            # the machine a chance to finish before reading the next block.
            hot = cool = 0
            required = 1
            while True:
                # Pause on the very first peak. Keep the in-flight digest
                # while checking for a transient on another CPU core.
                hot = hot + 1 if temperature >= 78 else 0
                if temperature >= 84 or hot >= 2:
                    raise RuntimeError("CPU too hot during model verification. Retry when idle.")
                if hot:
                    required = 10
                cool = cool + 1 if temperature <= 58 else 0
                if cool >= required:
                    break
                if self.paused >= 45:
                    raise RuntimeError("Model load paused too long waiting for CPU cooling. Retry when idle.")
                time.sleep(0.1)
                self.paused += 0.1
                temperature = self.temperature()
                if temperature is None:
                    raise RuntimeError("CPU temperature unavailable while cooling. Retry when idle.")
            self._slow_until = time.monotonic() + 2.0
        return temperature

    def chunks(self, handle):
        temperature = self.ready(settle=True)
        while True:
            # React to competing CPU work before the package heats up. Keep
            # the next burst small even if a single reading drops sharply.
            if self.busy() or (temperature is not None and temperature >= 60):
                self._slow_until = time.monotonic() + 2.0
            start = time.monotonic()
            slow = start < self._slow_until
            block = handle.read(MIB if slow else 2 * MIB)
            if not block:
                self.ready(settle=True)
                return
            yield block
            # Includes the caller's hashing and page eviction work. Never
            # catch up for time spent waiting on the SSD or for cooling.
            temperature = self.ready()
            rate = 160 if slow else 320 if temperature is None else 400
            delay = len(block) / (rate * MIB) - (time.monotonic() - start)
            if delay > 0:
                time.sleep(delay)
