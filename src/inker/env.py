"""Dynamic Google Colab runtime and GPU/VRAM hardware inspection utilities."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RuntimeHardwareInfo:
    """Snapshot of the active execution environment for experiment logging."""

    is_colab: bool
    os_name: str
    python_version: str
    cpu_count: int
    ram_total_gb: float | None
    disk_free_gb: float
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    gpu_vram_gb: float | None
    bf16_supported: bool
    recommended_7b_precision: str
    recommended_13b_precision: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_running_in_colab() -> bool:
    """Return True if executing inside a Google Colab runtime."""
    if "google.colab" in sys.modules:
        return True
    return os.environ.get("COLAB_RELEASE_TAG") is not None or os.path.exists("/content")


def _get_ram_total_gb() -> float | None:
    try:
        import psutil  # type: ignore[import-untyped]

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except Exception:
        return None
    return None


def _recommend_precision(vram_gb: float | None, bf16_supported: bool) -> tuple[str, str]:
    """Recommend safe precision/quantization for 7B and 13B models given detected VRAM."""
    if vram_gb is None:
        return ("cpu_only_not_recommended", "cpu_only_not_recommended")

    fp_dtype = "bfloat16" if bf16_supported else "float16"
    # Hidden states (layers 10-25) + attention extraction require extra headroom beyond weights.
    if vram_gb >= 38.0:
        return (fp_dtype, fp_dtype)
    if vram_gb >= 22.0:
        return (fp_dtype, "4bit")
    if vram_gb >= 14.0:
        # Typical Colab T4 (15-16 GB): 7B in 4-bit/8-bit is safe with attentions+hidden states.
        return ("4bit", "4bit_tight_or_upgrade_gpu")
    return ("4bit_small_dev_model_only", "insufficient_vram")


def detect_runtime_environment(disk_path: str = ".") -> RuntimeHardwareInfo:
    """Dynamically inspect runtime OS, CPU, RAM, disk, and GPU/VRAM without assumptions."""
    colab = is_running_in_colab()
    disk_usage = shutil.disk_usage(disk_path)
    disk_free_gb = round(disk_usage.free / (1024**3), 2)

    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_vram_gb: float | None = None
    bf16_supported = False

    try:
        import torch

        torch_version = torch.__version__
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = torch.version.cuda
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024**3), 2)
            bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except ImportError:
        pass

    rec_7b, rec_13b = _recommend_precision(gpu_vram_gb, bf16_supported)

    return RuntimeHardwareInfo(
        is_colab=colab,
        os_name=f"{platform.system()} {platform.release()}",
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=_get_ram_total_gb(),
        disk_free_gb=disk_free_gb,
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        bf16_supported=bf16_supported,
        recommended_7b_precision=rec_7b,
        recommended_13b_precision=rec_13b,
    )


def assert_colab_runtime(require_gpu: bool = True) -> RuntimeHardwareInfo:
    """Guard GPU/training/download routines so they never execute silently on a local machine."""
    info = detect_runtime_environment()
    if not info.is_colab:
        raise RuntimeError(
            "Refusing to run GPU/dataset/model workload outside Google Colab. "
            "Connect this notebook to a Google Colab runtime first."
        )
    if require_gpu and not info.cuda_available:
        raise RuntimeError(
            "Google Colab runtime detected, but no CUDA GPU is attached. "
            "Switch to a GPU runtime (e.g., T4 / L4 / A100) in Colab."
        )
    return info


def mount_google_drive(mount_point: str = "/content/drive") -> bool:
    """Mount Google Drive when running on Google Colab. Returns True if mounted."""
    if not is_running_in_colab():
        return False
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount(mount_point, force_remount=False)
        return os.path.exists(os.path.join(mount_point, "MyDrive"))
    except Exception as exc:
        print(f"[WARN] Could not mount Google Drive at {mount_point}: {exc}")
        return False
