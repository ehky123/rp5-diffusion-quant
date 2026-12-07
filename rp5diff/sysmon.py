"""메모리 / 온도 / 스로틀링 측정 도우미 (라즈베리파이 & 일반 리눅스/맥/윈도우)."""
from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import time

try:
    import psutil
except ImportError:  # psutil 없이도 동작은 하게
    psutil = None


def rss_mb() -> float:
    """현재 프로세스의 RSS(MB)."""
    if psutil is not None:
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except OSError:
        return float("nan")


def peak_rss_mb() -> float:
    """프로세스 시작 이후 최대 RSS(MB)."""
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1e6 if sys.platform == "darwin" else v * 1024 / 1e6  # mac: bytes, linux: KiB
    except ImportError:
        return float("nan")


def cpu_temp_c() -> float | None:
    """SoC 온도(°C). 라즈베리파이는 thermal_zone0 가 CPU 온도."""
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
    """`vcgencmd get_throttled` 결과. 0x0 이 아니면 저전압/스로틀링 이력이 있다는 뜻.

    bit0: 저전압, bit1: 주파수 제한, bit2: 스로틀링 중, bit3: 소프트 온도 제한
    bit16~19: 부팅 이후 위 상태가 한 번이라도 발생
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
    """백그라운드 스레드로 RSS 를 주기적으로 샘플링해 구간별 peak 를 잰다.

    ORT 추론 중에는 GIL 이 풀리므로 추론 도중의 메모리 피크도 잡힌다.
        with RssSampler() as s:
            ...추론...
        print(s.peak_mb)
    """

    def __init__(self, interval: float = 0.05, record: bool = False):
        self.interval = interval
        self.record = record  # True 면 (시각, RSS) 시계열을 저장 → peak_between() 사용 가능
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
        """perf_counter 기준 [t0, t1] 구간의 최대 RSS(MB). 샘플이 없으면 nan."""
        vals = [v for t, v in self.series if t0 <= t <= t1]
        if vals:
            return max(vals)
        if not self.series:
            return float("nan")
        mid = 0.5 * (t0 + t1)  # 구간이 샘플 간격보다 짧으면 가장 가까운 샘플로 대체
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
