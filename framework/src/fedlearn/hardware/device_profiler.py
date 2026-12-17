"""Hardware capability probing and lightweight telemetry sampling."""
from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def _read_meminfo_avail_mb() -> Optional[float]:
    text = _read_text("/proc/meminfo")
    if not text:
        return None
    fallback_kb: Optional[float] = None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return round(int(parts[1]) / 1024.0, 2)
        elif line.startswith("MemFree:") and fallback_kb is None:
            parts = line.split()
            if len(parts) >= 2:
                fallback_kb = float(parts[1])
    return round(fallback_kb / 1024.0, 2) if fallback_kb is not None else None


def avail_ram_mb() -> float:
    """Return available system memory in MiB across Linux, macOS, and fallback hosts."""
    linux_mb = _read_meminfo_avail_mb()
    if linux_mb is not None:
        return linux_mb
    try:
        import psutil  # lazy optional dependency
        return round(float(psutil.virtual_memory().available) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["vm_stat"], text=True, timeout=1.5)
            page_m = re.search(r"page size of (\d+) bytes", out)
            page_size = int(page_m.group(1)) if page_m else 4096
            pages = 0
            for key in ("Pages free", "Pages inactive", "Pages speculative"):
                m = re.search(rf"{key}:\s+(\d+)", out)
                if m:
                    pages += int(m.group(1))
            if pages > 0:
                return round((pages * page_size) / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024.0 * 1024.0), 2)
    except (ValueError, OSError):
        pass
    return 0.0


def shm_free_mb() -> Optional[float]:
    """Return free MiB on /dev/shm when present (container DataLoader SHM check)."""
    if not os.path.isdir("/dev/shm"):
        return None
    try:
        st = os.statvfs("/dev/shm")
        return round((st.f_bavail * st.f_frsize) / (1024.0 * 1024.0), 2)
    except OSError:
        return None


def process_rss_mb() -> float:
    """Return current process peak RSS in MiB (normalized across Linux KiB and macOS bytes)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 3)
    return round(rss / 1024.0, 3)


def _usable_cores() -> int:
    count: Optional[int] = None
    if hasattr(os, "sched_getaffinity"):
        try:
            count = len(os.sched_getaffinity(0))
        except OSError:
            count = None
    if not count:
        count = os.cpu_count() or 1
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus:
        try:
            parsed = int(slurm_cpus)
            if parsed > 0:
                count = min(count, parsed)
        except ValueError:
            pass
    return max(1, int(count))


def _local_scratch_dir(slurm_job_id: Optional[str]) -> str:
    slurm_tmp = os.environ.get("SLURM_TMPDIR", "").strip()
    if slurm_tmp:
        return slurm_tmp
    if slurm_job_id and os.path.isdir("/tmp"):
        return os.path.join("/tmp", f"fl_{slurm_job_id}")
    return tempfile.gettempdir()


def is_jetson_host(gpu_name: Optional[str] = None) -> bool:
    """Return True when running on NVIDIA Jetson / Tegra unified memory."""
    if os.path.exists("/etc/nv_tegra_release"):
        return True
    dt_model = _read_text("/proc/device-tree/model").lower()
    if any(tok in dt_model for tok in ("tegra", "orin", "jetson")):
        return True
    if gpu_name and any(tok in gpu_name.lower() for tok in ("tegra", "orin")):
        return True
    return False


def _cuda_mps_active() -> bool:
    pipe_dir = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
    if pipe_dir and os.path.isdir(pipe_dir):
        return True
    return os.path.exists("/tmp/nvidia-mps/control")


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return round(s[lo] + frac * (s[hi] - s[lo]), 3)


def _read_proc_io() -> Optional[Tuple[int, int]]:
    text = _read_text("/proc/self/io")
    if not text:
        return None
    r_bytes = w_bytes = 0
    for line in text.splitlines():
        if line.startswith("read_bytes:"):
            r_bytes = int(line.split(":", 1)[1].strip())
        elif line.startswith("write_bytes:"):
            w_bytes = int(line.split(":", 1)[1].strip())
    return r_bytes, w_bytes


@dataclass(frozen=True)
class HardwareProfile:
    """Detected compute, memory, and scheduler topology for runtime tuning."""

    arch: str
    os_name: str
    is_gh200: bool
    is_jetson: bool
    is_mps: bool
    usable_cores: int
    slurm_job_id: Optional[str]
    local_scratch_dir: str
    avail_ram_mb: float
    gpu_name: Optional[str]
    gpu_cc: Optional[Tuple[int, int]]
    gpu_mem_mb: float
    cuda_mps_active: bool
    shm_free_mb: Optional[float] = None
    unified_memory: bool = False
    has_cuda: bool = False


def detect_hardware() -> HardwareProfile:
    """Probe CPU, memory, scheduler scratch, and accelerator properties (torch imported lazily)."""
    arch = platform.machine().lower() or "unknown"
    os_name = platform.system().lower() or "unknown"
    slurm_job_id = os.environ.get("SLURM_JOB_ID") or None
    local_scratch = _local_scratch_dir(slurm_job_id)

    has_cuda = False
    is_mps = False
    gpu_name: Optional[str] = None
    gpu_cc: Optional[Tuple[int, int]] = None
    gpu_mem_mb = 0.0

    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            try:
                gpu_name = str(torch.cuda.get_device_name(0))
            except Exception:
                gpu_name = None
            try:
                cc = torch.cuda.get_device_capability(0)
                gpu_cc = (int(cc[0]), int(cc[1]))
            except Exception:
                gpu_cc = None
            try:
                props = torch.cuda.get_device_properties(0)
                gpu_mem_mb = round(float(props.total_memory) / (1024.0 * 1024.0), 2)
            except Exception:
                gpu_mem_mb = 0.0
        mps_backend = getattr(torch.backends, "mps", None)
        is_mps = bool(mps_backend is not None and mps_backend.is_available())
    except ImportError:
        pass

    jetson = is_jetson_host(gpu_name)
    is_arm = arch in ("aarch64", "arm64")
    gh200 = bool(
        is_arm
        and has_cuda
        and (
            (gpu_cc is not None and gpu_cc >= (9, 0))
            or (gpu_name is not None and "gh200" in gpu_name.lower())
        )
    )
    unified = bool(is_mps or jetson or gh200)

    return HardwareProfile(
        arch=arch,
        os_name=os_name,
        is_gh200=gh200,
        is_jetson=jetson,
        is_mps=is_mps,
        usable_cores=_usable_cores(),
        slurm_job_id=slurm_job_id,
        local_scratch_dir=local_scratch,
        avail_ram_mb=avail_ram_mb(),
        gpu_name=gpu_name,
        gpu_cc=gpu_cc,
        gpu_mem_mb=gpu_mem_mb,
        cuda_mps_active=_cuda_mps_active(),
        shm_free_mb=shm_free_mb(),
        unified_memory=unified,
        has_cuda=has_cuda,
    )


class TelemetrySampler:
    """Context manager sampling host RSS, I/O, and GPU utilization/power/thermals."""

    def __init__(self, profile: Optional[HardwareProfile] = None, interval_ms: int = 500) -> None:
        if interval_ms <= 0:
            raise ValueError(f"interval_ms must be > 0, got {interval_ms}")
        self.profile = profile
        self.interval_s = interval_ms / 1000.0
        self._interval_ms = int(interval_ms)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tegra_proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._wall_start = 0.0
        self._wall_end = 0.0
        self._cpu_start = 0.0
        self._cpu_end = 0.0
        self._io_start: Optional[Tuple[int, int]] = None
        self._io_end: Optional[Tuple[int, int]] = None
        self._peak_rss_mb = 0.0
        self._gpu_utils: List[float] = []
        self._gpu_mem_peak_mb: Optional[float] = None
        self._power_w: List[float] = []
        self._thermal_throttled = False
        self._nvml_handle: Any = None
        self._nvml_mod: Any = None
        self._jetson_gpu_load_path: Optional[str] = None
        self._jetson_sysfs_probed = False
        self._thermal_zone_paths: List[str] = []

    def __enter__(self) -> "TelemetrySampler":
        if self.profile is None:
            self.profile = detect_hardware()
        self._wall_start = time.monotonic()
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self._cpu_start = float(ru.ru_utime + ru.ru_stime)
        self._io_start = _read_proc_io()
        self._peak_rss_mb = process_rss_mb()

        if self.profile.is_jetson and shutil.which("tegrastats"):
            try:
                self._tegra_proc = subprocess.Popen(
                    ["tegrastats", "--interval", str(self._interval_ms)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            except OSError:
                self._tegra_proc = None
        elif self.profile.is_jetson:
            self._discover_jetson_sysfs()
        elif self.profile.has_cuda and not self.profile.is_jetson:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self._nvml_mod = pynvml
            except Exception:
                self._nvml_handle = None

        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="fedlearn-telemetry")
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._tegra_proc is not None:
            try:
                self._tegra_proc.terminate()
                self._tegra_proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._tegra_proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nvml_mod is not None:
            try:
                self._nvml_mod.nvmlShutdown()
            except Exception:
                pass
        self.sample_once()
        self._wall_end = time.monotonic()
        ru = resource.getrusage(resource.RUSAGE_SELF)
        self._cpu_end = float(ru.ru_utime + ru.ru_stime)
        self._io_end = _read_proc_io()

    def _run(self) -> None:
        if self._tegra_proc is not None and self._tegra_proc.stdout is not None:
            while not self._stop.is_set():
                line = self._tegra_proc.stdout.readline()
                if not line:
                    break
                self._parse_tegrastats(line)
                self._record_rss()
            return
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval_s)

    def _record_rss(self) -> None:
        rss = process_rss_mb()
        with self._lock:
            if rss > self._peak_rss_mb:
                self._peak_rss_mb = rss

    def _record_gpu_sample(
        self,
        util: Optional[float],
        mem_mb: Optional[float],
        power_w: Optional[float],
        throttled: bool,
    ) -> None:
        with self._lock:
            if util is not None:
                self._gpu_utils.append(util)
            if mem_mb is not None:
                self._gpu_mem_peak_mb = mem_mb if self._gpu_mem_peak_mb is None else max(self._gpu_mem_peak_mb, mem_mb)
            if power_w is not None:
                self._power_w.append(power_w)
            if throttled:
                self._thermal_throttled = True

    def _parse_tegrastats(self, line: str) -> None:
        util: Optional[float] = None
        mem_mb: Optional[float] = None
        power_w: Optional[float] = None
        throttled = False
        m_gpu = re.search(r"GR3D_FREQ\s+(\d+)%", line)
        if m_gpu:
            util = float(m_gpu.group(1))
        m_ram = re.search(r"RAM\s+(\d+)/\d+MB", line)
        if m_ram:
            mem_mb = float(m_ram.group(1))
        m_pwr = re.search(r"(?:VDD_IN|VDD_GPU_SOC|POM_5V_IN)\s+(\d+)mW", line)
        if m_pwr:
            power_w = float(m_pwr.group(1)) / 1000.0
        for m_temp in re.finditer(r"@(\d+(?:\.\d+)?)C", line):
            if float(m_temp.group(1)) >= 95.0:
                throttled = True
        self._record_gpu_sample(util, mem_mb, power_w, throttled)

    def _discover_jetson_sysfs(self) -> None:
        if self._jetson_sysfs_probed:
            return
        self._jetson_sysfs_probed = True
        for pattern in (
            "/sys/devices/gpu.0/load",
            "/sys/devices/*/load",
            "/sys/devices/platform/*/load",
            "/sys/devices/platform/*/*/load",
        ):
            matches = sorted(glob.glob(pattern))
            if matches:
                self._jetson_gpu_load_path = matches[0]
                break
        self._thermal_zone_paths = sorted(glob.glob("/sys/devices/virtual/thermal/thermal_zone*/temp"))

    def _sample_jetson_sysfs(self) -> None:
        self._discover_jetson_sysfs()
        util: Optional[float] = None
        throttled = False
        if self._jetson_gpu_load_path:
            raw = _read_text(self._jetson_gpu_load_path).strip()
            if raw.isdigit():
                util = float(raw) / 10.0
        for path in self._thermal_zone_paths:
            raw = _read_text(path).strip()
            if raw.lstrip("-").isdigit() and int(raw) >= 95000:
                throttled = True
                break
        self._record_gpu_sample(util, None, None, throttled)

    def _sample_nvml_or_smi(self) -> None:
        if self._nvml_handle is not None and self._nvml_mod is not None:
            try:
                nv = self._nvml_mod
                h = self._nvml_handle
                util = float(nv.nvmlDeviceGetUtilizationRates(h).gpu)
                mem_mb = float(nv.nvmlDeviceGetMemoryInfo(h).used) / (1024.0 * 1024.0)
                try:
                    power_w = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
                except Exception:
                    power_w = None
                throttled = False
                try:
                    reasons = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
                    throttled = bool(reasons & (0x20 | 0x40 | 0x80))
                except Exception:
                    pass
                self._record_gpu_sample(util, mem_mb, power_w, throttled)
                return
            except Exception:
                pass
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,power.draw,"
                        "clocks_throttle_reasons.sw_thermal_slowdown,"
                        "clocks_throttle_reasons.hw_thermal_slowdown",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=1.5,
                ).strip()
                if out:
                    parts = [p.strip() for p in out.splitlines()[0].split(",")]
                    util = float(parts[0]) if parts[0] not in ("", "N/A", "[N/A]") else None
                    mem_mb = float(parts[1]) if len(parts) > 1 and parts[1] not in ("", "N/A", "[N/A]") else None
                    power_w = float(parts[2]) if len(parts) > 2 and parts[2] not in ("", "N/A", "[N/A]") else None
                    throttled = any(p.lower() == "active" for p in parts[3:5])
                    self._record_gpu_sample(util, mem_mb, power_w, throttled)
            except Exception:
                pass

    def sample_once(self) -> None:
        self._record_rss()
        prof = self.profile
        if prof is None:
            return
        if prof.is_jetson:
            if self._tegra_proc is None:
                self._sample_jetson_sysfs()
        elif prof.has_cuda:
            self._sample_nvml_or_smi()

    def summary(self) -> Dict[str, Any]:
        """Return aggregated timing, RSS, GPU utilization, power, energy, and thermal status."""
        end_wall = self._wall_end if self._wall_end > 0 else time.monotonic()
        wall_s = max(0.0, end_wall - self._wall_start)
        end_cpu = self._cpu_end if self._cpu_end > 0 else sum(resource.getrusage(resource.RUSAGE_SELF)[:2])
        cpu_s = max(0.0, end_cpu - self._cpu_start)
        with self._lock:
            utils = list(self._gpu_utils)
            mem_peak = self._gpu_mem_peak_mb
            powers = list(self._power_w)
            throttled = self._thermal_throttled
            peak_rss = self._peak_rss_mb

        power_mean = round(sum(powers) / len(powers), 3) if powers else None
        energy_j = round(power_mean * wall_s, 3) if power_mean is not None else None
        out: Dict[str, Any] = {
            "wall_s": round(wall_s, 6),
            "cpu_s": round(cpu_s, 6),
            "peak_rss_mb": round(peak_rss, 3),
            "gpu_util_p50": _percentile(utils, 50.0),
            "gpu_util_p95": _percentile(utils, 95.0),
            "gpu_mem_peak_mb": round(mem_peak, 3) if mem_peak is not None else None,
            "power_mean_w": power_mean,
            "energy_j": energy_j,
            "thermal_throttled": throttled,
        }
        if self._io_start is not None and self._io_end is not None:
            out["io_read_mb"] = round(max(0, self._io_end[0] - self._io_start[0]) / (1024.0 * 1024.0), 4)
            out["io_write_mb"] = round(max(0, self._io_end[1] - self._io_start[1]) / (1024.0 * 1024.0), 4)
        return out
