from __future__ import annotations

import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


DEFAULT_GH_PROXIES = (
    ("gh-proxy.org", "https://gh-proxy.org"),
    ("hk.gh-proxy.org", "https://hk.gh-proxy.org"),
    ("cdn.gh-proxy.org", "https://cdn.gh-proxy.org"),
    ("gh-proxy.com", "https://gh-proxy.com"),
)
HF_MIRROR_HOST = "https://hf-mirror.com"


@dataclass(frozen=True)
class ToolSpec:
    """Upstream download specification for optional/required CLI binaries."""

    id: str
    name: str
    exe_name: str
    zip_member_hint: str
    size_mb: float
    download_url: str
    description: str


TOOL_SPECS: dict[str, ToolSpec] = {
    "ffmpeg": ToolSpec(
        id="ffmpeg",
        name="FFmpeg 编码核心",
        exe_name="ffmpeg.exe" if sys.platform == "win32" else "ffmpeg",
        zip_member_hint="ffmpeg.exe",
        size_mb=196.7,
        download_url="https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
        description="官方 BtbN GitHub 构建包，负责 MP4 编码、WebP/GIF 导出与音频流封装（必选）",
    ),
    "gifsicle": ToolSpec(
        id="gifsicle",
        name="gifsicle 体积压缩器",
        exe_name="gifsicle.exe" if sys.platform == "win32" else "gifsicle",
        zip_member_hint="gifsicle.exe",
        size_mb=0.22,
        download_url="https://eternallybored.org/misc/gifsicle/releases/gifsicle-1.95-win64.zip",
        description="负责微信/QQ 表情包 GIF 有损压缩与帧调色板极限瘦身（可选）",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and pros/cons documentation for an upscale or RIFE model."""

    id: str
    kind: str  # "upscale" | "rife"
    name: str
    badge: str
    filename: str
    suitable: str
    pros: str
    cons: str
    size_mb: float
    vram_hint: str
    download_url: str
    arch: str  # "spandrel" | "none" | "v4.26" | "v4.26.heavy"
    recommended: bool = False


UPSCALE_MODELS: dict[str, ModelSpec] = {
    "realesrgan_anime_6b": ModelSpec(
        id="realesrgan_anime_6b",
        kind="upscale",
        name="RealESRGAN Anime 6B",
        badge="二次元首推",
        filename="upscale/RealESRGAN_x4plus_anime_6B.pth",
        suitable="动漫、二次元、Q 版手绘、网点较多的低清表情包",
        pros="去 GIF 抖动网点极强，线条干净锐利、色块平整无涂抹感",
        cons="处理真人照片、摄影表情包时容易出现轻微油画感",
        size_mb=17.1,
        vram_hint="约 1.5 GB",
        download_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        arch="spandrel",
        recommended=True,
    ),
    "realesr_animevideov3": ModelSpec(
        id="realesr_animevideov3",
        kind="upscale",
        name="RealESR AnimeVideo v3",
        badge="轻量极速",
        filename="upscale/realesr-animevideov3.pth",
        suitable="长动图（>60 帧）、入门显卡（2–4GB 显存）或追求秒出图",
        pros="仅 2.4 MB，推理速度比 6B 快 3–4 倍，时序闪烁极少",
        cons="重度网点或极糊小图的细节重构能力略弱于 Anime 6B",
        size_mb=2.4,
        vram_hint="约 0.5 GB",
        download_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        arch="spandrel",
    ),
    "ultrasharp_4x": ModelSpec(
        id="ultrasharp_4x",
        kind="upscale",
        name="4x-UltraSharp",
        badge="写实 / 文字",
        filename="upscale/4x-UltraSharp.pth",
        suitable="真人影视截图、熊猫头、带清晰文字或混合风格的表情包",
        pros="通用锐度高，文字边缘与真实纹理还原清晰自然，不油画",
        cons="体积较大（64 MB），耗时约为 Anime 6B 的 2.5 倍",
        size_mb=63.9,
        vram_hint="约 2.5 GB",
        download_url="https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth",
        arch="spandrel",
    ),
    "realesrgan_x4plus": ModelSpec(
        id="realesrgan_x4plus",
        kind="upscale",
        name="RealESRGAN x4plus",
        badge="通用强降噪",
        filename="upscale/RealESRGAN_x4plus.pth",
        suitable="高压缩、模糊严重、带明显 JPEG 块状噪点的真人/风景图",
        pros="去压缩块和噪点能力极强，色彩稳健",
        cons="极小文字或细碎纹理偶尔偏平滑，推理较慢",
        size_mb=63.9,
        vram_hint="约 2.5 GB",
        download_url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        arch="spandrel",
    ),
    "none": ModelSpec(
        id="none",
        kind="upscale",
        name="关闭 AI 超分（仅插帧）",
        badge="原分辨率",
        filename="",
        suitable="原图已经很清晰（>= 600px），只想提高到 60fps 或压小体积",
        pros="零超分耗时、不改原画像素细节",
        cons="无法消除原图已有的锯齿与 GIF 抖动网点",
        size_mb=0.0,
        vram_hint="0 GB",
        download_url="",
        arch="none",
    ),
}

RIFE_MODELS: dict[str, ModelSpec] = {
    "rife_v4_26": ModelSpec(
        id="rife_v4_26",
        kind="rife",
        name="RIFE v4.26 标准版",
        badge="均衡推荐",
        filename="rife/flownet_v4.26.pkl",
        suitable="绝大多数表情包 3× / 60fps 插帧",
        pros="速度快、线条连贯稳定、对中端显卡极其友好",
        cons="极大幅度甩手或快速转头时，抗撕裂略逊于 Heavy 版",
        size_mb=23.5,
        vram_hint="约 0.8 GB",
        download_url="https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.pkl",
        arch="v4.26",
        recommended=True,
    ),
    "rife_v4_26_heavy": ModelSpec(
        id="rife_v4_26_heavy",
        kind="rife",
        name="RIFE v4.26 Heavy",
        badge="高画质增强",
        filename="rife/flownet_v4.26.heavy.pkl",
        suitable="大位移、甩头/挥手/烟雾复杂遮挡的动作表情包",
        pros="特征编码通道翻倍，大幅运动下的肢体与发丝更完整、鬼影更少",
        cons="计算耗时约为标准版的 1.6 倍",
        size_mb=23.8,
        vram_hint="约 1.2 GB",
        download_url="https://github.com/HolyWu/vs-rife/releases/download/model/flownet_v4.26.heavy.pkl",
        arch="v4.26.heavy",
    ),
}


def get_upscale_spec(model_id: str) -> ModelSpec:
    return UPSCALE_MODELS.get(model_id, UPSCALE_MODELS["realesrgan_anime_6b"])


def get_rife_spec(model_id: str) -> ModelSpec:
    return RIFE_MODELS.get(model_id, RIFE_MODELS["rife_v4_26"])


def resolve_model_path(spec: ModelSpec, models_dir: Path | str) -> Path | None:
    if not spec.filename:
        return None
    return Path(models_dir) / spec.filename


def is_model_installed(spec: ModelSpec, models_dir: Path | str) -> bool:
    if spec.arch == "none":
        return True
    p = resolve_model_path(spec, models_dir)
    return bool(p is not None and p.is_file() and p.stat().st_size > 10_000)


def serialize_catalog(models_dir: Path | str) -> dict[str, list[dict]]:
    def _serialize(specs: dict[str, ModelSpec]) -> list[dict]:
        out: list[dict] = []
        for s in specs.values():
            d = asdict(s)
            p = resolve_model_path(s, models_dir)
            d["installed"] = is_model_installed(s, models_dir)
            d["local_path"] = str(p) if p else ""
            out.append(d)
        return out

    return {
        "upscale": _serialize(UPSCALE_MODELS),
        "rife": _serialize(RIFE_MODELS),
    }


def build_download_candidates(
    raw_url: str,
    mirror_mode: str = "auto",
    custom_gh_proxy: str = "",
) -> list[tuple[str, str]]:
    """Build ordered (source_label, url) candidates for GitHub / HuggingFace acceleration."""
    mode = (mirror_mode or "auto").strip().lower()
    url = raw_url.strip()
    if not url:
        return []

    if url.startswith("https://github.com/"):
        if mode == "direct":
            return [("GitHub 官方直连", url)]
        if mode == "custom":
            prefix = (custom_gh_proxy or "").strip().rstrip("/")
            if prefix:
                return [("自定义加速源", f"{prefix}/{url}"), ("GitHub 官方直连", url)]
        return [
            (f"{label} 加速", f"{host}/{url}") for label, host in DEFAULT_GH_PROXIES
        ] + [("GitHub 官方直连", url)]

    if url.startswith("https://huggingface.co/"):
        if mode == "direct":
            return [("HuggingFace 官方直连", url)]
        mirror_url = url.replace("https://huggingface.co/", f"{HF_MIRROR_HOST}/", 1)
        return [("HF-Mirror 国内加速", mirror_url), ("HuggingFace 官方直连", url)]

    return [("官方直连", url)]


def _race_candidates(
    candidates: list[tuple[str, str]],
    timeout: float = 4.0,
) -> list[tuple[str, str]]:
    """Concurrently probe candidates with HEAD and place fastest reachable ones first."""
    if len(candidates) <= 1:
        return candidates

    def _check(item: tuple[int, tuple[str, str]]) -> tuple[int, bool, float, tuple[str, str]]:
        idx, (label, url) = item
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url, method="HEAD", headers={"User-Agent": "EX-Gif-Studio/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 400:
                    return idx, True, time.perf_counter() - t0, (label, url)
        except Exception:
            pass
        return idx, False, 999.0, (label, url)

    with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
        probed = list(pool.map(_check, enumerate(candidates)))

    reachable = [x[3] for x in sorted((p for p in probed if p[1]), key=lambda p: p[2])]
    unreachable = [x[3] for x in probed if not x[1]]
    return reachable + unreachable


def _download_with_mirrors(
    raw_url: str,
    dest_path: Path,
    *,
    mirror_mode: str = "auto",
    custom_gh_proxy: str = "",
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[Path, str]:
    """Stream download trying fastest reachable mirror first and atomically moving .part file."""
    candidates = build_download_candidates(
        raw_url, mirror_mode=mirror_mode, custom_gh_proxy=custom_gh_proxy
    )
    if not candidates:
        raise ValueError("缺少下载地址")

    if (mirror_mode or "auto").strip().lower() == "auto" and len(candidates) > 1:
        if progress_cb is not None:
            progress_cb(0, 0, "正在智能选源...")
        ordered = _race_candidates(candidates, timeout=4.0)
    else:
        ordered = candidates

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part = dest_path.with_suffix(dest_path.suffix + ".part")
    errors: list[str] = []

    for label, url in ordered:
        if part.exists():
            part.unlink(missing_ok=True)
        if progress_cb is not None:
            progress_cb(0, 0, f"连接 {label}...")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "EX-Gif-Studio/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                total = int(resp.headers.get("Content-Length", "0") or 0)
                done = 0
                if progress_cb is not None:
                    progress_cb(0, total, label)
                with part.open("wb") as f:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress_cb is not None:
                            progress_cb(done, total, label)
            if done <= 0 or not part.exists():
                raise RuntimeError("返回内容为空")
            shutil.move(str(part), str(dest_path))
            return dest_path, label
        except Exception as exc:
            part.unlink(missing_ok=True)
            errors.append(f"{label}: {exc}")

    raise RuntimeError("所有下载源均失败 -> " + " | ".join(errors))


def download_model(
    spec: ModelSpec,
    models_dir: Path | str,
    progress_cb: Callable[..., None] | None = None,
    mirror_mode: str = "auto",
    custom_gh_proxy: str = "",
) -> tuple[Path, str]:
    """Download a model weight using mirror acceleration with fallback."""
    target = resolve_model_path(spec, models_dir)
    if target is None or not spec.download_url:
        raise ValueError(f"模型无需下载或缺少下载地址: {spec.id}")

    def _relay(done: int, total: int, label: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(done, total, label)
        except TypeError:
            progress_cb(done, total)

    return _download_with_mirrors(
        spec.download_url,
        target,
        mirror_mode=mirror_mode,
        custom_gh_proxy=custom_gh_proxy,
        progress_cb=_relay,
    )


def download_tool(
    tool_id: str,
    bin_dir: Path | str,
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    mirror_mode: str = "auto",
    custom_gh_proxy: str = "",
) -> tuple[Path, str]:
    """Download upstream Windows binary archive (ffmpeg / gifsicle) and extract exe to bin_dir."""
    spec = TOOL_SPECS.get(tool_id)
    if spec is None:
        raise ValueError(f"未知工具: {tool_id}")
    if sys.platform != "win32":
        raise RuntimeError(f"内置压缩包自动提取仅支持 Windows；请通过系统包管理器安装 {tool_id}")

    out_dir = Path(bin_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_tmp = out_dir / f".download_{tool_id}.zip"
    target_exe = out_dir / spec.exe_name

    _, source_label = _download_with_mirrors(
        spec.download_url,
        zip_tmp,
        mirror_mode=mirror_mode,
        custom_gh_proxy=custom_gh_proxy,
        progress_cb=progress_cb,
    )
    try:
        with zipfile.ZipFile(zip_tmp, "r") as zf:
            members = [
                m for m in zf.namelist() if m.lower().endswith(f"/{spec.zip_member_hint.lower()}")
                or Path(m).name.lower() == spec.zip_member_hint.lower()
            ]
            if not members:
                raise RuntimeError(f"压缩包中未找到 {spec.zip_member_hint}")
            part_exe = target_exe.with_suffix(".exe.part")
            with zf.open(members[0], "r") as src, part_exe.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            shutil.move(str(part_exe), str(target_exe))
    finally:
        zip_tmp.unlink(missing_ok=True)

    return target_exe, source_label


def probe_download_mirrors(custom_gh_proxy: str = "") -> list[dict[str, Any]]:
    """Probe latency and reachability of built-in GitHub/HuggingFace mirrors and direct URLs."""
    gh_sample = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
    hf_sample = "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"

    targets: list[tuple[str, str, str]] = [
        (host_name.replace(".", "_"), f"{host_name} (GitHub 加速)", f"{host}/{gh_sample}")
        for host_name, host in DEFAULT_GH_PROXIES
    ]
    custom_prefix = (custom_gh_proxy or "").strip().rstrip("/")
    if custom_prefix:
        targets.append(("custom", "自定义加速源", f"{custom_prefix}/{gh_sample}"))
    targets.extend(
        [
            ("github_direct", "GitHub 官方直连", gh_sample),
            ("hf_mirror", "HF-Mirror (HuggingFace 加速)", f"{HF_MIRROR_HOST}/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"),
            ("hf_direct", "HuggingFace 官方直连", hf_sample),
        ]
    )

    def _probe(item: tuple[str, str, str]) -> dict[str, Any]:
        tid, label, url = item
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "EX-Gif-Studio/1.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                ms = int(round((time.perf_counter() - t0) * 1000))
                return {"id": tid, "name": label, "ok": True, "latency_ms": ms, "detail": f"HTTP {resp.status}"}
        except Exception as exc:
            ms = int(round((time.perf_counter() - t0) * 1000))
            return {"id": tid, "name": label, "ok": False, "latency_ms": ms, "detail": type(exc).__name__}

    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        return list(pool.map(_probe, targets))
