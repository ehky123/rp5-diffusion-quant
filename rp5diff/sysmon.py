"""Helpers to measure memory / temperature / throttling (Raspberry Pi and ordinary Linux/macOS/Windows)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import time

try:
    import psutil
except ImportError:  # still works without psutil
    psutil = None


def rss_mb() -> float:
    """RSS of the current process (MB)."""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        return float("nan")


def peak_rss_mb() -> float:
    """Maximum RSS since the process started (MB)."""
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1e6 if sys.platform == "darwin" else v * 1024 / 1e6  # mac: bytes, linux: KiB
    except ImportError:
        return float("nan")


def cpu_temp_c() -> float | None:
    """SoC temperature (°C). On the Raspberry Pi, thermal_zone0 is the CPU temperature."""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def cpu_freq_mhz() -> float | None:
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            return int(f.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled() -> str | None:
    """Output of `vcgencmd get_throttled`. Anything other than 0x0 means under-voltage/throttling has occurred.

    bit0: under-voltage, bit1: frequency capped, bit2: throttled now, bit3: soft temperature limit
    bit16-19: the states above have occurred at least once since boot
    """
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return out.strip().split("=")[-1] or None
    except (OSError, subprocess.SubprocessError):
        return None


def system_info() -> dict:
    info = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        with open("/proc/device-tree/model") as f:
            info["board"] = f.read().strip("\x00\n ")
    except OSError:
        pass
    if psutil is not None:
        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1e9, 2)
        info["ram_available_gb"] = round(vm.available / 1e9, 2)
        info["swap_total_gb"] = round(psutil.swap_memory().total / 1e9, 2)
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
    except ImportError:
        pass
    return info


class RssSampler:
    """Samples RSS periodically in a background thread to measure the peak of each interval.

    ORT releases the GIL during inference, so memory peaks in the middle of inference are caught too.
        with RssSampler() as s:
            ...inference...
        print(s.peak_mb)
    """

    def __init__(self, interval: float = 0.05, record: bool = False):
        self.interval = interval
        self.record = record  # if True, keeps the (time, RSS) series → peak_between() can be used
        self.series: list[tuple[float, float]] = []
        self.peak_mb = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self):
        v = rss_mb()
        self.peak_mb = max(self.peak_mb, v)
        if self.record:
            self.series.append((time.perf_counter(), v))

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            time.sleep(self.interval)

    def peak_between(self, t0: float, t1: float) -> float:
        """Maximum RSS (MB) in the interval [t0, t1] of perf_counter. nan if there are no samples."""
        vals = [v for t, v in self.series if t0 <= t <= t1]
        if vals:
            return max(vals)
        if not self.series:
            return float("nan")
        mid = 0.5 * (t0 + t1)  # if the interval is shorter than the sampling interval, use the nearest sample instead
        return min(self.series, key=lambda tv: abs(tv[0] - mid))[1]

    def reset(self):
        self.peak_mb = rss_mb()

    def __enter__(self):
        self.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.peak_mb = max(self.peak_mb, rss_mb())
        return False
