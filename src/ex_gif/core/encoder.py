from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def run_subprocess(cmd: list[str], label: str = "FFmpeg") -> None:
    """Run a CLI tool subprocess without opening a console window on Windows."""
    kwargs: dict = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{label} 执行失败 ({proc.returncode}):\n{proc.stdout}")


def build_pts_expr(pts_list: list[int]) -> str:
    """Build a balanced binary-tree FFmpeg setpts expression mapping frame N to PTS."""

    def _tree(lo: int, hi: int) -> str:
        if lo == hi:
            return str(pts_list[lo])
        mid = (lo + hi) // 2
        return f"if(lte(N\\,{mid})\\,{_tree(lo, mid)}\\,{_tree(mid + 1, hi)})"

    return _tree(0, len(pts_list) - 1)


def _flatten_alpha_for_video(img: Image.Image, bg: tuple[int, int, int] = (14, 17, 23)) -> Image.Image:
    if img.mode != "RGBA":
        return img.convert("RGB")
    base = Image.new("RGBA", img.size, (*bg, 255))
    return Image.alpha_composite(base, img).convert("RGB")


def write_png_sequence(
    frames: list[Image.Image], frame_dir: Path, flatten_alpha: bool = False
) -> Path:
    """Save PNG frames as frame_0000.png ... and return the FFmpeg input pattern."""
    frame_dir.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        out_img = _flatten_alpha_for_video(frame) if flatten_alpha else frame
        out_img.save(frame_dir / f"frame_{idx:04d}.png", compress_level=1)
    return frame_dir / "frame_%04d.png"


def encode_gif_vfr(
    ffmpeg_path: Path,
    frame_pattern: Path,
    palette_png: Path,
    delays: list[int],
    loop_count: int,
    max_colors: int,
    gif_out: Path,
    has_alpha: bool = False,
) -> None:
    """Encode an exact-VFR GIF with ordered Bayer dithering and optional transparency."""
    ticks = [max(2, round(d / 10)) for d in delays]
    pts_ticks = [0]
    for t in ticks[:-1]:
        pts_ticks.append(pts_ticks[-1] + t)
    pts_expr = build_pts_expr(pts_ticks)
    final_cs = ticks[-1]

    if has_alpha:
        pal_filter = f"palettegen=stats_mode=diff:max_colors={max_colors}:reserve_transparent=on:transparency_color=ffffff"
        use_filter = f"[0:v]settb=1/100,setpts={pts_expr}[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=5:alpha_threshold=128:diff_mode=rectangle"
    else:
        pal_filter = f"palettegen=stats_mode=diff:max_colors={max_colors}"
        use_filter = f"[0:v]settb=1/100,setpts={pts_expr}[v];[v][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"

    run_subprocess(
        [
            str(ffmpeg_path),
            "-y",
            "-framerate",
            "100",
            "-i",
            str(frame_pattern),
            "-vf",
            pal_filter,
            str(palette_png),
        ],
        "FFmpeg",
    )
    run_subprocess(
        [
            str(ffmpeg_path),
            "-y",
            "-framerate",
            "100",
            "-i",
            str(frame_pattern),
            "-i",
            str(palette_png),
            "-fps_mode",
            "passthrough",
            "-lavfi",
            use_filter,
            "-loop",
            str(loop_count),
            "-final_delay",
            str(final_cs),
            str(gif_out),
        ],
        "FFmpeg",
    )


def _try_gifsicle_lossy(
    gifsicle_path: Path, src_gif: Path, work_dir: Path, limit_bytes: int
) -> bool:
    """Apply progressive gifsicle lossy optimization; returns True if now <= limit_bytes."""
    for lossy in (35, 65):
        opt_gif = work_dir / f"opt_{lossy}.gif"
        try:
            run_subprocess(
                [str(gifsicle_path), "-O3", f"--lossy={lossy}", "-o", str(opt_gif), str(src_gif)],
                "gifsicle",
            )
        except Exception:
            return False
        if opt_gif.is_file() and opt_gif.stat().st_size < src_gif.stat().st_size:
            shutil.move(str(opt_gif), str(src_gif))
        if src_gif.stat().st_size <= limit_bytes:
            return True
    return src_gif.stat().st_size <= limit_bytes


def encode_emoji_gif(
    ffmpeg_path: Path,
    frames: list[Image.Image],
    delays: list[int],
    loop_count: int,
    temp_root: Path,
    gif_out: Path,
    max_mb: float = 4.8,
    has_alpha: bool = False,
    gifsicle_path: Path | None = None,
    use_gifsicle: bool = True,
) -> tuple[int, int]:
    """Encode a compact WeChat/QQ-friendly GIF under max_mb with optional gifsicle."""
    w, h = frames[0].size
    limit_bytes = int(max_mb * 1024 * 1024)
    candidates = (480, 400, 360, 320, 280, 240)
    chosen_size = (w, h)
    can_gifsicle = bool(use_gifsicle and gifsicle_path is not None and gifsicle_path.is_file())

    for idx_try, max_w in enumerate(candidates):
        nw = min(w, max_w)
        nw += nw % 2
        nh = round(h * nw / w)
        nh += nh % 2
        chosen_size = (nw, nh)
        resized = (
            frames
            if (nw, nh) == (w, h)
            else [f.resize((nw, nh), Image.Resampling.LANCZOS) for f in frames]
        )
        emo_dir = temp_root / f"emoji_{nw}"
        emo_pattern = write_png_sequence(resized, emo_dir, flatten_alpha=False)
        encode_gif_vfr(
            ffmpeg_path,
            emo_pattern,
            emo_dir / "palette_emoji.png",
            delays,
            loop_count=loop_count,
            max_colors=128,
            gif_out=gif_out,
            has_alpha=has_alpha,
        )
        if gif_out.stat().st_size <= limit_bytes:
            break
        if can_gifsicle and gifsicle_path is not None:
            if _try_gifsicle_lossy(gifsicle_path, gif_out, emo_dir, limit_bytes):
                break
        if idx_try == len(candidates) - 1:
            break

    return chosen_size


def encode_webp(
    frames: list[Image.Image],
    delays: list[int],
    loop_count: int,
    webp_out: Path,
    quality: int = 88,
) -> None:
    """Save a 24-bit/RGBA Animated WebP with exact per-frame millisecond durations."""
    if len(frames) == 1:
        frames[0].save(webp_out, quality=quality, method=3)
        return
    frames[0].save(
        webp_out,
        save_all=True,
        append_images=frames[1:],
        duration=delays,
        loop=loop_count,
        quality=quality,
        method=3,
    )


def encode_apng(
    frames: list[Image.Image],
    delays: list[int],
    loop_count: int,
    apng_out: Path,
) -> None:
    """Save lossless full-alpha Animated PNG (APNG)."""
    if len(frames) == 1:
        frames[0].save(apng_out, format="PNG")
        return
    frames[0].save(
        apng_out,
        save_all=True,
        append_images=frames[1:],
        format="PNG",
        duration=delays,
        loop=loop_count,
        disposal=2,
    )


def encode_mp4_cfr(
    ffmpeg_path: Path,
    frame_pattern: Path,
    fps: int,
    mp4_out: Path,
) -> None:
    """Encode constant-framerate H.264 MP4."""
    run_subprocess(
        [
            str(ffmpeg_path),
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_pattern),
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_out),
        ],
        "FFmpeg",
    )


def encode_mp4_vfr(
    ffmpeg_path: Path,
    frames: list[Image.Image],
    delays: list[int],
    temp_dir: Path,
    mp4_out: Path,
) -> None:
    """Encode variable-framerate H.264 MP4 preserving exact per-frame delays."""
    mp4_frames = frames + [frames[-1]]
    mp4_pattern = write_png_sequence(mp4_frames, temp_dir, flatten_alpha=True)
    pts_ms = [0]
    for d in delays:
        pts_ms.append(pts_ms[-1] + d)
    mp4_pts_expr = build_pts_expr(pts_ms)
    run_subprocess(
        [
            str(ffmpeg_path),
            "-y",
            "-framerate",
            "1000",
            "-i",
            str(mp4_pattern),
            "-vf",
            f"settb=1/1000,setpts={mp4_pts_expr}",
            "-fps_mode",
            "passthrough",
            "-video_track_timescale",
            "1000",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4_out),
        ],
        "FFmpeg",
    )


def save_comparison(
    orig_frame: Image.Image,
    upscaled_frame: Image.Image,
    interp_frame: Image.Image,
    out_path: Path,
) -> None:
    """Save side-by-side comparison PNG (Original nearest vs SR vs RIFE mid-frame)."""
    w, h = upscaled_frame.size
    orig_flat = _flatten_alpha_for_video(orig_frame).resize((w, h), Image.Resampling.NEAREST)
    sr_flat = _flatten_alpha_for_video(upscaled_frame)
    mid_flat = _flatten_alpha_for_video(interp_frame)

    banner_h = 40
    gap = 8
    canvas = Image.new("RGB", (w * 3 + gap * 2, h + banner_h), (24, 24, 28))

    panels = [
        ("Original (Nearest)", orig_flat),
        ("Super-Res", sr_flat),
        ("RIFE v4.26 Interp", mid_flat),
    ]
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()

    for idx, (label, im) in enumerate(panels):
        x = idx * (w + gap)
        canvas.paste(im, (x, banner_h))
        draw.text((x + 12, 10), label, fill=(240, 240, 245), font=font)

    canvas.save(out_path)


def make_ascii_temp_dir(output_dir: Path) -> Path:
    """Create a clean ASCII temp directory under output_dir."""
    temp_dir = output_dir / ".tmp_exgif"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir
