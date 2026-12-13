from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


def _strip_gpu_vendor(name: str) -> str:
    cleaned = re.sub(r"^NVIDIA\s+(?:GeForce\s+)?", "", name.strip(), flags=re.IGNORECASE)
    return cleaned or name.strip()


def _build_gpu_entry(
    index: int,
    gpu_name: str,
    vram_mb: int,
    compute_cap: tuple[int, int],
) -> dict[str, Any]:
    cc = (int(compute_cap[0]), int(compute_cap[1]))
    cc_str = f"{cc[0]}.{cc[1]}"
    name_l = gpu_name.lower()
    is_gtx_16 = "gtx 16" in name_l or "gtx16" in name_l

    has_tc = (cc >= (8, 0)) or (cc == (7, 0)) or (cc == (7, 5) and not is_gtx_16)
    tf32_avail = cc >= (8, 0)
    if has_tc and tf32_avail:
        tc_reason = f"{gpu_name} (CUDA {cc_str}) 支持 Tensor Core (FP16 / BF16 / TF32)"
    elif has_tc:
        tc_reason = f"{gpu_name} (CUDA {cc_str}) 支持 Tensor Core (FP16 矩阵加速)"
    elif is_gtx_16:
        tc_reason = (
            f"{gpu_name}（Turing 无 Tensor Core 型号）不支持 Tensor Core，已禁用（RTX 20 系及以上支持）"
        )
    else:
        tc_reason = (
            f"{gpu_name}（算力 {cc_str}）不含 Tensor Core 硬件单元，已禁用（需 Volta / RTX 20 系及以上）"
        )

    fp16_ok = cc >= (5, 3)
    fp16_reason = "" if fp16_ok else f"显卡算力 {cc_str} 低于 5.3，不支持硬件 FP16"
    fp16_warn = ""
    if fp16_ok and not has_tc:
        if cc < (7, 0):
            fp16_warn = f"算力 {cc_str}（Pascal 及更早架构）FP16 吞吐极低，强烈建议使用 FP32"
        else:
            fp16_warn = (
                "当前显卡不含 Tensor Core，半精度推理通常慢于 FP32 且部分 RRDB 模型易溢出（仅显存吃紧时建议手动开启）"
            )

    bf16_ok = cc >= (8, 0)
    bf16_reason = (
        ""
        if bf16_ok
        else f"当前显卡算力 {cc_str}，需要 Ampere 及以上架构 (sm_80+，如 RTX 30/40/50 系) 才支持硬件 BF16"
    )

    rec_prec = "fp16" if has_tc else "fp32"

    return {
        "index": index,
        "device_id": f"cuda:{index}",
        "name": gpu_name,
        "short_name": _strip_gpu_vendor(gpu_name),
        "vram_mb": int(vram_mb),
        "compute_cap": [cc[0], cc[1]],
        "compute_cap_str": cc_str,
        "tensor_core": has_tc,
        "tf32_available": tf32_avail,
        "tc_reason": tc_reason,
        "fp16_available": fp16_ok,
        "fp16_reason": fp16_reason,
        "fp16_warn": fp16_warn,
        "bf16_available": bf16_ok,
        "bf16_reason": bf16_reason,
        "recommended_precision": rec_prec,
        "recommended_tensor_core": has_tc,
    }


@dataclass
class HardwareCapabilities:
    """Detected NVIDIA GPU / CPU capabilities and strict feature-gating matrix."""

    platform: str
    gpu_name: str
    vram_mb: int
    compute_cap: tuple[int, int] | None
    has_cuda: bool
    gpus: list[dict[str, Any]] = field(default_factory=list)
    devices: dict[str, dict[str, Any]] = field(default_factory=dict)
    precisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    tensor_core: dict[str, Any] = field(default_factory=dict)
    recommended: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compute_cap_str"] = (
            f"{self.compute_cap[0]}.{self.compute_cap[1]}" if self.compute_cap else None
        )
        return d


def build_hardware_profile(
    *,
    gpus: list[dict[str, Any] | tuple[str, int, tuple[int, int]]] | None = None,
    gpu_name: str = "CPU",
    vram_mb: int = 0,
    compute_cap: tuple[int, int] | None = None,
    platform_name: str | None = None,
) -> HardwareCapabilities:
    """Construct full NVIDIA CUDA + CPU capability matrix from probed GPU metadata."""
    plat = platform_name or sys.platform
    gpu_entries: list[dict[str, Any]] = []

    if gpus:
        for i, item in enumerate(gpus):
            if isinstance(item, dict):
                idx = int(item.get("index", i))
                name = str(item.get("name", f"NVIDIA GPU {idx}"))
                mem = int(item.get("vram_mb", 0))
                cc_raw = item.get("compute_cap")
                if cc_raw is not None:
                    gpu_entries.append(_build_gpu_entry(idx, name, mem, (int(cc_raw[0]), int(cc_raw[1]))))
            else:
                name, mem, cc_tup = item
                gpu_entries.append(_build_gpu_entry(i, str(name), int(mem), cc_tup))
    elif compute_cap is not None and gpu_name and gpu_name != "CPU":
        gpu_entries.append(_build_gpu_entry(0, gpu_name, vram_mb, compute_cap))

    has_cuda = len(gpu_entries) > 0
    primary = gpu_entries[0] if has_cuda else None

    primary_name = str(primary["name"]) if primary else "CPU"
    primary_vram = int(primary["vram_mb"]) if primary else 0
    primary_cc = (
        (int(primary["compute_cap"][0]), int(primary["compute_cap"][1])) if primary else None
    )
    has_tc = bool(primary["tensor_core"]) if primary else False
    tf32_avail = bool(primary["tf32_available"]) if primary else False
    tc_reason = (
        str(primary["tc_reason"])
        if primary
        else "未检测到支持 CUDA 的 NVIDIA 显卡，Tensor Core 不可用"
    )

    devices = {
        "cuda": {
            "available": has_cuda,
            "label": "NVIDIA GPU (CUDA)",
            "reason": (
                f"检测到 {len(gpu_entries)} 张 NVIDIA CUDA 显卡（主卡: {primary_name}）"
                if has_cuda
                else "未检测到支持 CUDA 的 NVIDIA 独立显卡（仅可使用 CPU 模式）"
            ),
        },
        "cpu": {
            "available": True,
            "label": "CPU 模式",
            "reason": "通用兼容模式（自动使用 FP32 单精度，无需 NVIDIA 显卡）",
        },
    }

    fp16_cuda_ok = bool(primary["fp16_available"]) if primary else False
    bf16_cuda_ok = bool(primary["bf16_available"]) if primary else False

    precisions = {
        "fp16": {
            "label": "FP16 半精度",
            "available_cuda": fp16_cuda_ok,
            "available_cpu": False,
            "reason_cuda": (
                str(primary["fp16_reason"]) if primary else "无可用 NVIDIA CUDA 显卡"
            ),
            "warn_cuda": str(primary["fp16_warn"]) if primary else "",
            "reason_cpu": "CPU 兼容模式固定使用 FP32，不支持半精度加速",
            "suitable": "配备 Tensor Core 的 NVIDIA RTX 显卡首选；无 Tensor Core 显卡仅建议显存吃紧时手动开启",
            "pros": "显存占用减半；RTX 20 / 30 / 40 / 50 系触发 Tensor Core 显著提速",
            "cons": "无 Tensor Core 显卡推理慢于 FP32 且部分 RRDB 模型易溢出（已内置 NaN 自动回退 FP32）",
        },
        "bf16": {
            "label": "BF16 脑浮点",
            "available_cuda": bf16_cuda_ok,
            "available_cpu": False,
            "reason_cuda": (
                str(primary["bf16_reason"]) if primary else "无可用 NVIDIA CUDA 显卡"
            ),
            "warn_cuda": "",
            "reason_cpu": "CPU 兼容模式固定使用 FP32，不支持硬件 BF16",
            "suitable": "Ampere 及更新架构 (RTX 30 / 40 / 50 系, sm_80+) 跑重型模型防溢出首选",
            "pros": "显存减半，动态范围与 FP32 一致几乎不溢出，并可触发 Tensor Core",
            "cons": "仅支持算力 8.0 及以上显卡 (sm_80+)，更早架构不可用",
        },
        "fp32": {
            "label": "FP32 单精度",
            "available_cuda": True,
            "available_cpu": True,
            "reason_cuda": "",
            "warn_cuda": "",
            "reason_cpu": "",
            "suitable": "无 Tensor Core 显卡、CPU 模式或追求零误差稳定基准",
            "pros": "32 位单精度零溢出，全系 NVIDIA 显卡与 CPU 100% 兼容",
            "cons": "显存占用翻倍，无法利用 RTX 显卡的 Tensor Core 半精度倍速",
        },
    }

    tensor_core = {
        "available": has_tc,
        "tf32_available": tf32_avail,
        "label": "Tensor Core 矩阵加速",
        "reason": tc_reason,
        "suitable": "NVIDIA RTX 20 / 30 / 40 / 50 系列及计算卡 (Volta+)",
        "pros": "结合 FP16 / BF16 大幅加速超分卷积与光流矩阵运算（Ampere+ 还支持 TF32）",
        "cons": "无 Tensor Core 显卡及 CPU 模式均不可用",
    }

    recommended = {
        "device": str(primary["device_id"]) if primary else "cpu",
        "precision": str(primary["recommended_precision"]) if primary else "fp32",
        "use_tensor_core": bool(primary["recommended_tensor_core"]) if primary else False,
    }

    return HardwareCapabilities(
        platform=plat,
        gpu_name=primary_name,
        vram_mb=primary_vram,
        compute_cap=primary_cc,
        has_cuda=has_cuda,
        gpus=gpu_entries,
        devices=devices,
        precisions=precisions,
        tensor_core=tensor_core,
        recommended=recommended,
    )


_CACHED_HW: HardwareCapabilities | None = None


def detect_hardware_fast(force_refresh: bool = False) -> HardwareCapabilities:
    """Probe all local NVIDIA GPUs quickly via nvidia-smi without importing PyTorch DLLs."""
    global _CACHED_HW
    if _CACHED_HW is not None and not force_refresh:
        return _CACHED_HW

    probed_gpus: list[dict[str, Any]] = []
    try:
        kwargs: dict[str, Any] = {}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
            **kwargs,
        )
        if proc.returncode == 0:
            for fallback_idx, raw_ln in enumerate(proc.stdout.splitlines()):
                ln = raw_ln.strip()
                if not ln:
                    continue
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    idx = int(parts[0])
                except ValueError:
                    idx = fallback_idx
                name = parts[1]
                try:
                    mem = int(float(parts[2]))
                except ValueError:
                    mem = 0
                cc_parts = parts[3].split(".")
                if len(cc_parts) == 2:
                    try:
                        cc = (int(cc_parts[0]), int(cc_parts[1]))
                    except ValueError:
                        continue
                    probed_gpus.append({"index": idx, "name": name, "vram_mb": mem, "compute_cap": cc})
    except Exception:
        pass

    _CACHED_HW = build_hardware_profile(gpus=probed_gpus, platform_name=sys.platform)
    return _CACHED_HW


def get_gpu_entry(hw: HardwareCapabilities, device: str) -> dict[str, Any] | None:
    """Find the GPU entry matching 'cuda' or 'cuda:<idx>', defaulting to GPU 0."""
    if not hw.has_cuda or not hw.gpus:
        return None
    dev = (device or "").strip().lower()
    if dev == "cuda":
        return hw.gpus[0]
    if dev.startswith("cuda:"):
        target = dev
        for g in hw.gpus:
            if str(g.get("device_id", "")).lower() == target:
                return g
        return hw.gpus[0]
    return hw.gpus[0]


def validate_execution_settings(
    hw: HardwareCapabilities,
    device: str,
    precision: str,
    use_tensor_core: bool,
) -> tuple[str, str, bool]:
    """Clamp requested device/precision/tensor-core to what selected hardware actually supports."""
    raw_dev = (device or "").strip().lower()
    if raw_dev == "cpu" or not hw.has_cuda or not hw.gpus:
        return "cpu", "fp32", False

    if not raw_dev.startswith("cuda"):
        return "cpu", "fp32", False

    gpu = get_gpu_entry(hw, raw_dev)
    if gpu is None:
        return "cpu", "fp32", False

    dev = str(gpu["device_id"])
    prec = (precision or "").strip().lower()
    avail_map = {
        "fp16": bool(gpu.get("fp16_available", False)),
        "bf16": bool(gpu.get("bf16_available", False)),
        "fp32": True,
    }
    if prec not in avail_map or not avail_map[prec]:
        prec = str(gpu.get("recommended_precision", "fp32"))

    tc = bool(use_tensor_core and gpu.get("tensor_core", False))
    return dev, prec, tc
