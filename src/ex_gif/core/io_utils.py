from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class AnimationData:
    """Loaded animation frames and timing metadata."""

    frames: list[Image.Image]
    delays: list[int]
    loop_count: int
    orig_format: str
    width: int
    height: int
    total_ms: int
    avg_fps: float
    file_size: int
    has_alpha: bool = False


def read_webp_anmf_durations(path: Path) -> list[int]:
    """Read exact millisecond per-frame durations from RIFF ANMF chunks in an animated WebP."""
    data = path.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return []
    pos = 12
    durations: list[int] = []
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        if chunk_id == b"ANMF" and pos + 24 <= len(data):
            dur = int.from_bytes(data[pos + 20 : pos + 23], "little")
            durations.append(max(10, dur))
        pos += 8 + chunk_size + (chunk_size & 1)
    return durations


def bleed_transparent_rgb(rgba_img: Image.Image, iterations: int = 6) -> Image.Image:
    """Spread foreground RGB colors into transparent pixels to avoid dark halo edges on upscale."""
    arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8).copy()
    rgb = arr[..., :3].astype(np.float32)
    valid = arr[..., 3] > 8
    if valid.all() or not valid.any():
        return Image.fromarray(arr[..., :3], mode="RGB")

    for _ in range(iterations):
        if valid.all():
            break
        padded_rgb = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        padded_val = np.pad(valid.astype(np.float32), ((1, 1), (1, 1)), mode="constant")
        acc_rgb = np.zeros_like(rgb)
        acc_w = np.zeros(valid.shape, dtype=np.float32)
        h, w = valid.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nw = padded_val[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
                acc_rgb += padded_rgb[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nw[..., None]
                acc_w += nw
        fill_mask = (~valid) & (acc_w > 0)
        if not fill_mask.any():
            break
        rgb[fill_mask] = acc_rgb[fill_mask] / acc_w[fill_mask, None]
        valid = valid | fill_mask

    return Image.fromarray(rgb.clip(0, 255).round().astype(np.uint8), mode="RGB")


def load_animation(path: Path | str, preserve_alpha: bool = True) -> AnimationData:
    """Load GIF, WebP, APNG, disguised-extension GIF, or static image (with optional Alpha)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {file_path}")

    file_size = file_path.stat().st_size
    rgba_frames: list[Image.Image] = []
    delays: list[int] = []
    has_alpha = False

    with Image.open(file_path) as img:
        orig_format = (img.format or file_path.suffix.lstrip(".")).upper()
        loop_count = int(img.info.get("loop", 0) or 0)
        n_frames = max(1, getattr(img, "n_frames", 1))
        for i in range(n_frames):
            img.seek(i)
            delay = int(img.info.get("duration", 100) or 100)
            delays.append(max(10, delay))
            rgba = img.convert("RGBA")
            if preserve_alpha and not has_alpha:
                if int(np.asarray(rgba)[..., 3].min()) < 250:
                    has_alpha = True
            rgba_frames.append(rgba)

    if orig_format == "WEBP" and len(rgba_frames) > 1:
        anmf_durs = read_webp_anmf_durations(file_path)
        if len(anmf_durs) == len(rgba_frames):
            delays = anmf_durs

    frames = rgba_frames if (preserve_alpha and has_alpha) else [f.convert("RGB") for f in rgba_frames]
    w, h = frames[0].size
    total_ms = sum(delays)
    avg_fps = (len(frames) * 1000.0 / total_ms) if total_ms > 0 else 0.0
    return AnimationData(
        frames=frames,
        delays=delays,
        loop_count=loop_count,
        orig_format=orig_format,
        width=w,
        height=h,
        total_ms=total_ms,
        avg_fps=avg_fps,
        file_size=file_size,
        has_alpha=bool(preserve_alpha and has_alpha),
    )


def detect_loop_mode(
    frames: list[Image.Image], requested: str = "auto"
) -> tuple[str, float, float]:
    """Detect whether last-to-first wrap is a continuous loop or a hard cut."""
    if len(frames) < 2:
        return "cut", 0.0, 0.0
    arrays = [np.asarray(f, dtype=np.float32)[..., :3] for f in frames]
    adj_mads = [
        float(np.abs(arrays[i + 1] - arrays[i]).mean()) for i in range(len(arrays) - 1)
    ]
    mean_adj = float(np.mean(adj_mads))
    wrap_mad = float(np.abs(arrays[0] - arrays[-1]).mean())
    if requested != "auto":
        return requested, mean_adj, wrap_mad
    mode = "seamless" if wrap_mad <= 1.6 * max(mean_adj, 1e-6) else "cut"
    return mode, mean_adj, wrap_mad


def find_peak_motion_index(frames: list[Image.Image]) -> int:
    """Return index i with largest MAD to i+1 for visual quality inspection."""
    if len(frames) < 2:
        return 0
    arrays = [np.asarray(f, dtype=np.float32)[..., :3] for f in frames]
    mads = [
        float(np.abs(arrays[i + 1] - arrays[i]).mean()) for i in range(len(arrays) - 1)
    ]
    return int(np.argmax(mads))
