from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ex_gif.core.hardware import detect_hardware_fast, validate_execution_settings


def _resolve_project_root() -> Path:
    env_home = os.environ.get("EX_GIF_HOME", "").strip()
    if env_home and Path(env_home).exists():
        return Path(env_home).resolve()
    pkg_dir = Path(__file__).resolve().parent
    if pkg_dir.parent.name == "app" and pkg_dir.parent.parent.name == "runtime":
        return pkg_dir.parent.parent.parent
    return pkg_dir.parent.parent


PROJECT_ROOT = _resolve_project_root()
ASSETS_DIR = (
    PROJECT_ROOT / "assets"
    if (PROJECT_ROOT / "assets").exists()
    else PROJECT_ROOT / "runtime" / "assets"
)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


def _discover_models_dir() -> str:
    candidates = [
        PROJECT_ROOT / "models",
        Path.home() / ".cache" / "ex-gif" / "models",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(PROJECT_ROOT / "models")


def _discover_binary(name: str) -> str:
    exe_name = f"{name}.exe" if sys.platform == "win32" else name
    local = PROJECT_ROOT / "bin" / exe_name
    if local.is_file():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    return str(local)


@dataclass
class PresetSpec:
    """Named processing preset exposed in GUI and CLI."""

    key: str
    label: str
    description: str
    target_fps: int
    multiplier: int
    scale: float
    formats: list[str] = field(default_factory=list)


PRESETS: dict[str, PresetSpec] = {
    "wechat_emoji": PresetSpec(
        key="wechat_emoji",
        label="微信/QQ 表情包 (<5MB) + 60fps WebP",
        description="60fps 时间轴插帧，导出 <5MB 50fps 表情包 GIF 与 60fps 真彩 WebP",
        target_fps=60,
        multiplier=3,
        scale=2.0,
        formats=["emoji_gif", "webp"],
    ),
    "full_60fps": PresetSpec(
        key="full_60fps",
        label="60fps 极致全套 (MP4 / WebP / GIF)",
        description="2× 超分 + 60fps 插帧，导出 MP4、WebP、50fps 高清 GIF 与表情包 GIF",
        target_fps=60,
        multiplier=3,
        scale=2.0,
        formats=["mp4", "webp", "hd_gif", "emoji_gif"],
    ),
    "triple_smooth": PresetSpec(
        key="triple_smooth",
        label="3× 倍率保留原节奏",
        description="按原每帧延迟精确 3 等分插帧，保留原变速呼吸感",
        target_fps=0,
        multiplier=3,
        scale=2.0,
        formats=["hd_gif", "emoji_gif", "webp", "mp4"],
    ),
    "sr_only": PresetSpec(
        key="sr_only",
        label="仅超分去网点（不插帧）",
        description="只用 AI 超分去除 GIF 抖动网格并 2× 锐化放大",
        target_fps=0,
        multiplier=1,
        scale=2.0,
        formats=["hd_gif", "emoji_gif", "webp"],
    ),
}


@dataclass
class AppConfig:
    """Persistent application configuration."""

    models_dir: str = field(default_factory=_discover_models_dir)
    ffmpeg_path: str = field(default_factory=lambda: _discover_binary("ffmpeg"))
    gifsicle_path: str = field(default_factory=lambda: _discover_binary("gifsicle"))
    output_dir: str = str(PROJECT_ROOT / "output")
    default_preset: str = "full_60fps"
    emoji_max_mb: float = 4.8
    copy_to_desktop: bool = False
    # Hardware & precision settings
    hardware_initialized: bool = False
    device: str = "cuda:0"
    precision: str = "fp32"
    use_tensor_core: bool = False
    # Model & quality options
    upscale_model_id: str = "realesrgan_anime_6b"
    rife_model_id: str = "rife_v4_26"
    scene_cut_protect: bool = True
    preserve_alpha: bool = True
    use_gifsicle: bool = True
    # Model & tool download acceleration ("auto" | "direct" | "custom")
    download_mirror: str = "auto"
    custom_gh_proxy: str = ""
    setup_prompt_dismissed: bool = False


def load_config(path: Path | None = None, auto_init_hardware: bool = True) -> AppConfig:
    """Load AppConfig from JSON and auto-detect optimal hardware on first launch."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    defaults = AppConfig()
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}

    cfg = AppConfig(
        models_dir=str(raw.get("models_dir", defaults.models_dir)),
        ffmpeg_path=str(raw.get("ffmpeg_path", defaults.ffmpeg_path)),
        gifsicle_path=str(raw.get("gifsicle_path", defaults.gifsicle_path)),
        output_dir=str(raw.get("output_dir", defaults.output_dir)),
        default_preset=str(raw.get("default_preset", defaults.default_preset)),
        emoji_max_mb=float(raw.get("emoji_max_mb", defaults.emoji_max_mb)),
        copy_to_desktop=bool(raw.get("copy_to_desktop", defaults.copy_to_desktop)),
        hardware_initialized=bool(raw.get("hardware_initialized", False)),
        device=str(raw.get("device", defaults.device)),
        precision=str(raw.get("precision", defaults.precision)),
        use_tensor_core=bool(raw.get("use_tensor_core", defaults.use_tensor_core)),
        upscale_model_id=str(raw.get("upscale_model_id", defaults.upscale_model_id)),
        rife_model_id=str(raw.get("rife_model_id", defaults.rife_model_id)),
        scene_cut_protect=bool(raw.get("scene_cut_protect", defaults.scene_cut_protect)),
        preserve_alpha=bool(raw.get("preserve_alpha", defaults.preserve_alpha)),
        use_gifsicle=bool(raw.get("use_gifsicle", defaults.use_gifsicle)),
        download_mirror=str(raw.get("download_mirror", defaults.download_mirror)),
        custom_gh_proxy=str(raw.get("custom_gh_proxy", defaults.custom_gh_proxy)),
        setup_prompt_dismissed=bool(raw.get("setup_prompt_dismissed", defaults.setup_prompt_dismissed)),
    )

    # Portable fallback if saved paths came from a different machine
    if not Path(cfg.models_dir).exists():
        cfg.models_dir = defaults.models_dir
    if not Path(cfg.ffmpeg_path).is_file():
        cfg.ffmpeg_path = defaults.ffmpeg_path
    if not Path(cfg.gifsicle_path).is_file():
        cfg.gifsicle_path = defaults.gifsicle_path

    if auto_init_hardware:
        hw = detect_hardware_fast()
        if not cfg.hardware_initialized:
            cfg.device = str(hw.recommended["device"])
            cfg.precision = str(hw.recommended["precision"])
            cfg.use_tensor_core = bool(hw.recommended["use_tensor_core"])
            cfg.hardware_initialized = True
            if cfg_path == DEFAULT_CONFIG_PATH or cfg_path.exists():
                save_config(cfg, cfg_path)
        else:
            dev, prec, tc = validate_execution_settings(
                hw, cfg.device, cfg.precision, cfg.use_tensor_core
            )
            cfg.device, cfg.precision, cfg.use_tensor_core = dev, prec, tc

    return cfg


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    """Save AppConfig to JSON with readable UTF-8 formatting."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return cfg_path
