from __future__ import annotations

import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

from ex_gif.config import AppConfig
from ex_gif.core.encoder import (
    encode_apng,
    encode_emoji_gif,
    encode_gif_vfr,
    encode_mp4_cfr,
    encode_mp4_vfr,
    encode_webp,
    make_ascii_temp_dir,
    save_comparison,
    write_png_sequence,
)
from ex_gif.core.errors import CancelledError
from ex_gif.core.hardware import detect_hardware_fast, get_gpu_entry, validate_execution_settings
from ex_gif.core.interpolator import RifeInterpolator
from ex_gif.core.io_utils import detect_loop_mode, find_peak_motion_index, load_animation
from ex_gif.core.models import get_rife_spec, get_upscale_spec, resolve_model_path
from ex_gif.core.upscaler import AnimeUpscaler


@dataclass
class EnhanceOptions:
    """User-configurable parameters for a single processing run."""

    target_fps: int = 60  # 0 = use multiplier mode
    multiplier: int = 3
    scale: float = 2.0
    loop_mode: str = "auto"  # auto | seamless | cut
    formats: list[str] = field(default_factory=lambda: ["mp4", "webp", "hd_gif", "emoji_gif"])
    emoji_max_mb: float = 4.8
    output_dir: Path | None = None
    copy_to: Path | None = None
    keep_temp: bool = False
    # Model, hardware, precision & quality flags
    upscale_model_id: str | None = None
    rife_model_id: str | None = None
    device: str | None = None
    precision: str | None = None
    use_tensor_core: bool | None = None
    scene_cut_protect: bool | None = None
    preserve_alpha: bool | None = None
    use_gifsicle: bool | None = None


@dataclass
class PipelineResult:
    """Outputs and summary metrics from a finished pipeline run."""

    input_path: Path
    output_files: dict[str, Path]
    compare_path: Path | None
    orig_size: tuple[int, int]
    out_size: tuple[int, int]
    orig_frames: int
    out_frames: int
    duration_ms: int
    out_fps: float
    loop_mode_used: str
    has_alpha: bool = False


def _emit(cb: Callable | None, *args) -> None:
    if cb is not None:
        cb(*args)


def _export_selected_formats(
    *,
    frames: list[Image.Image],
    delays: list[int],
    cfr_fps: int,
    loop_count: int,
    has_alpha: bool,
    options: EnhanceOptions,
    ffmpeg_path: Path,
    gifsicle_path: Path | None,
    use_gifsicle: bool,
    output_dir: Path,
    stem: str,
    progress_cb: Callable[[int, str], None] | None,
    log_cb: Callable[[str], None] | None,
) -> dict[str, Path]:
    temp_dir = make_ascii_temp_dir(output_dir)
    selected = set(options.formats)
    outputs: dict[str, Path] = {}

    try:
        # 1. MP4
        if "mp4" in selected:
            _emit(progress_cb, 76, "正在编码 MP4...")
            mp4_tmp = temp_dir / "out.mp4"
            if cfr_fps > 0:
                mp4_out = output_dir / f"{stem}_{cfr_fps}fps.mp4"
                mp4_pattern = write_png_sequence(frames, temp_dir / "mp4", flatten_alpha=True)
                encode_mp4_cfr(ffmpeg_path, mp4_pattern, cfr_fps, mp4_tmp)
            else:
                mp4_out = output_dir / f"{stem}_{options.multiplier}x_HD.mp4"
                encode_mp4_vfr(ffmpeg_path, frames, delays, temp_dir / "mp4", mp4_tmp)
            shutil.move(str(mp4_tmp), str(mp4_out))
            outputs["mp4"] = mp4_out
            _emit(log_cb, f"已生成 MP4: {mp4_out.name} ({mp4_out.stat().st_size / 1024:.1f} KB)")

        # 2. Animated WebP
        if "webp" in selected:
            _emit(progress_cb, 82, "正在编码真彩 Animated WebP...")
            tag = f"{cfr_fps}fps" if cfr_fps > 0 else f"{options.multiplier}x_HD"
            webp_out = output_dir / f"{stem}_{tag}.webp"
            encode_webp(frames, delays, loop_count, webp_out, quality=88)
            outputs["webp"] = webp_out
            _emit(log_cb, f"已生成 WebP: {webp_out.name} ({webp_out.stat().st_size / 1024:.1f} KB)")

        # 3. Lossless Transparent APNG
        if "apng" in selected:
            _emit(progress_cb, 86, "正在编码无损 APNG...")
            tag = f"{cfr_fps}fps" if cfr_fps > 0 else f"{options.multiplier}x"
            apng_out = output_dir / f"{stem}_{tag}_HD.apng"
            encode_apng(frames, delays, loop_count, apng_out)
            outputs["apng"] = apng_out
            _emit(log_cb, f"已生成 APNG: {apng_out.name} ({apng_out.stat().st_size / 1024:.1f} KB)")

        # Prepare 50fps resampled frames when cfr_fps > 50 for GIF formats
        if cfr_fps > 50 and ("hd_gif" in selected or "emoji_gif" in selected):
            n_out = len(frames)
            n_gif = max(1, round(n_out * 50 / cfr_fps))
            gif_frames = [frames[round(i * n_out / n_gif) % n_out] for i in range(n_gif)]
            gif_delays = [20] * n_gif
            gif_tag = "50fps"
        else:
            gif_frames = frames
            gif_delays = delays
            gif_tag = f"{cfr_fps}fps" if cfr_fps > 0 else f"{options.multiplier}x"

        # 4. HD GIF
        if "hd_gif" in selected:
            _emit(progress_cb, 91, "正在编码高清 GIF...")
            hd_dir = temp_dir / "gif_hd"
            hd_pattern = write_png_sequence(gif_frames, hd_dir, flatten_alpha=False)
            hd_tmp = temp_dir / "out_hd.gif"
            hd_out = output_dir / f"{stem}_{gif_tag}_HD.gif"
            encode_gif_vfr(
                ffmpeg_path,
                hd_pattern,
                hd_dir / "palette_hd.png",
                gif_delays,
                loop_count=loop_count,
                max_colors=256,
                gif_out=hd_tmp,
                has_alpha=has_alpha,
            )
            shutil.move(str(hd_tmp), str(hd_out))
            outputs["hd_gif"] = hd_out
            _emit(log_cb, f"已生成高清 GIF: {hd_out.name} ({hd_out.stat().st_size / 1024:.1f} KB)")

        # 5. WeChat/QQ Emoji GIF (< max_mb)
        if "emoji_gif" in selected:
            _emit(progress_cb, 95, "正在编码微信/QQ 表情包 GIF...")
            emo_tmp = temp_dir / "out_emoji.gif"
            emo_out = output_dir / f"{stem}_{gif_tag}_emoji.gif"
            emo_size = encode_emoji_gif(
                ffmpeg_path,
                gif_frames,
                gif_delays,
                loop_count=loop_count,
                temp_root=temp_dir,
                gif_out=emo_tmp,
                max_mb=options.emoji_max_mb,
                has_alpha=has_alpha,
                gifsicle_path=gifsicle_path,
                use_gifsicle=use_gifsicle,
            )
            shutil.move(str(emo_tmp), str(emo_out))
            outputs["emoji_gif"] = emo_out
            _emit(
                log_cb,
                f"已生成表情包 GIF ({emo_size[0]}x{emo_size[1]}): "
                f"{emo_out.name} ({emo_out.stat().st_size / 1024:.1f} KB)",
            )
    finally:
        if not options.keep_temp and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    if options.copy_to is not None:
        copy_dir = Path(options.copy_to)
        copy_dir.mkdir(parents=True, exist_ok=True)
        for key in ("mp4", "webp", "apng", "emoji_gif", "hd_gif"):
            if key in outputs and (key != "hd_gif" or "emoji_gif" not in outputs):
                shutil.copy2(outputs[key], copy_dir / outputs[key].name)
        _emit(log_cb, f"已同步复制到: {copy_dir}")

    return outputs


def run_animation_pipeline(
    input_path: Path | str,
    options: EnhanceOptions,
    config: AppConfig,
    progress_cb: Callable[[int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> PipelineResult:
    """Super-resolve and interpolate an input GIF/WebP/APNG/static emoji."""
    src = Path(input_path).resolve()
    output_dir = Path(options.output_dir or config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_path = Path(config.ffmpeg_path)
    gifsicle_path = Path(config.gifsicle_path) if config.gifsicle_path else None

    hw = detect_hardware_fast()
    dev, prec, use_tc = validate_execution_settings(
        hw,
        options.device or config.device,
        options.precision or config.precision,
        config.use_tensor_core if options.use_tensor_core is None else options.use_tensor_core,
    )
    preserve_alpha = config.preserve_alpha if options.preserve_alpha is None else options.preserve_alpha
    scene_cut = config.scene_cut_protect if options.scene_cut_protect is None else options.scene_cut_protect
    use_gifsicle = config.use_gifsicle if options.use_gifsicle is None else options.use_gifsicle

    up_spec = get_upscale_spec(options.upscale_model_id or config.upscale_model_id)
    rife_spec = get_rife_spec(options.rife_model_id or config.rife_model_id)

    selected_gpu = get_gpu_entry(hw, dev) if dev.startswith("cuda") else None
    dev_label = (
        f"{dev.upper()} ({selected_gpu['name']})" if selected_gpu else "CPU 兼容模式"
    )
    _emit(
        log_cb,
        f"运行配置: 设备={dev_label}, 精度={prec.upper()}, "
        f"TensorCore={'开' if use_tc else '关'}, 超分={up_spec.name}, 插帧={rife_spec.name}",
    )
    _emit(progress_cb, 3, f"正在加载 {src.name}...")

    anim = load_animation(src, preserve_alpha=preserve_alpha)
    _emit(
        log_cb,
        f"已加载 {src.name} ({anim.orig_format}): {anim.width}x{anim.height}, "
        f"{len(anim.frames)} 帧, 时长 {anim.total_ms}ms ({anim.avg_fps:.2f} fps)"
        + (", 含透明通道 RGBA" if anim.has_alpha else ""),
    )

    loop_mode, mean_adj, wrap_mad = detect_loop_mode(anim.frames, options.loop_mode)
    _emit(log_cb, f"循环模式: {loop_mode} (相邻MAD={mean_adj:.2f}, 首尾MAD={wrap_mad:.2f})")

    # Stage 1: Super-Resolution (or direct Lanczos/bypass when model='none')
    if up_spec.arch == "none":
        tw = round(anim.width * options.scale)
        th = round(anim.height * options.scale)
        tw += tw % 2
        th += th % 2
        upscaled = [
            f if (tw, th) == f.size else f.resize((tw, th), Image.Resampling.LANCZOS)
            for f in anim.frames
        ]
        _emit(log_cb, f"已跳过 AI 超分，输出分辨率: {tw}x{th}")
    else:
        up_path = resolve_model_path(up_spec, config.models_dir)
        if up_path is None or not up_path.is_file():
            raise FileNotFoundError(f"超分模型尚未下载: {up_spec.name} ({up_path})")
        _emit(progress_cb, 8, f"正在使用 {up_spec.name} ({prec.upper()}) 超分...")
        upscaler = AnimeUpscaler(
            up_path,
            device=dev,
            precision=prec,
            use_tensor_core=use_tc,
        )
        try:
            upscaled = upscaler.upscale_frames(
                anim.frames,
                target_scale=options.scale,
                progress_cb=lambda i, n: _emit(
                    progress_cb, 8 + int(32 * i / max(1, n)), f"超分进度 {i}/{n}"
                ),
                cancel_event=cancel_event,
            )
        finally:
            upscaler.close()

    out_w, out_h = upscaled[0].size
    _emit(log_cb, f"超分阶段完成: {out_w}x{out_h}")

    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("任务已取消")

    # Stage 2: Frame Interpolation
    cfr_fps = options.target_fps if len(anim.frames) > 1 else 0
    cut_thresh = 32.0 if scene_cut else 0.0

    if len(anim.frames) == 1:
        out_frames = upscaled
        out_delays = [100]
        cfr_fps = 0
        _emit(log_cb, "输入为单帧静态图，跳过插帧。")
    elif cfr_fps > 0 or options.multiplier > 1:
        rife_path = resolve_model_path(rife_spec, config.models_dir)
        if rife_path is None or not rife_path.is_file():
            raise FileNotFoundError(f"插帧模型尚未下载: {rife_spec.name} ({rife_path})")
        rife = RifeInterpolator(
            rife_path,
            arch=rife_spec.arch,
            device=dev,
            precision=prec,
            use_tensor_core=use_tc,
            scene_cut_threshold=cut_thresh,
        )
        try:
            if cfr_fps > 0:
                _emit(progress_cb, 42, f"正在使用 {rife_spec.name} 插帧至 {cfr_fps}fps...")
                out_frames = rife.interpolate_target_fps(
                    upscaled,
                    anim.delays,
                    target_fps=cfr_fps,
                    loop_mode=loop_mode,
                    progress_cb=lambda i, n: _emit(
                        progress_cb, 42 + int(32 * i / max(1, n)), f"RIFE 插帧 {i}/{n}"
                    ),
                    cancel_event=cancel_event,
                    cut_cb=lambda a, b: _emit(log_cb, f"检测到镜头切换 F{a}→F{b}，已保护不融合"),
                )
                n_out = len(out_frames)
                out_delays = [
                    round((i + 1) * 1000 / cfr_fps) - round(i * 1000 / cfr_fps)
                    for i in range(n_out)
                ]
            else:
                _emit(progress_cb, 42, f"正在使用 {rife_spec.name} 执行 {options.multiplier}× 插帧...")
                out_frames, out_delays = rife.interpolate_multiplier(
                    upscaled,
                    anim.delays,
                    multiplier=options.multiplier,
                    loop_mode=loop_mode,
                    progress_cb=lambda i, n: _emit(
                        progress_cb, 42 + int(32 * i / max(1, n)), f"RIFE 插帧 {i}/{n}"
                    ),
                    cancel_event=cancel_event,
                    cut_cb=lambda a, b: _emit(log_cb, f"检测到镜头切换 F{a}→F{b}，已保护不融合"),
                )
        finally:
            rife.close()
    else:
        out_frames = upscaled
        out_delays = anim.delays

    total_out_ms = sum(out_delays)
    actual_fps = (len(out_frames) * 1000.0 / total_out_ms) if total_out_ms > 0 else 0.0
    _emit(
        log_cb,
        f"插帧完成: {len(out_frames)} 帧, 时长 {total_out_ms}ms ({actual_fps:.2f} fps)",
    )

    stem = src.stem
    compare_path = output_dir / f"{stem}_compare.png"
    if len(anim.frames) > 1 and cfr_fps > 0:
        starts = [0]
        for d in anim.delays:
            starts.append(starts[-1] + d)
        peak_i = find_peak_motion_index(anim.frames)
        mid_ms = starts[peak_i] + 0.5 * anim.delays[peak_i]
        mid_k = min(len(out_frames) - 1, max(0, round(mid_ms * cfr_fps / 1000.0)))
        save_comparison(anim.frames[peak_i], upscaled[peak_i], out_frames[mid_k], compare_path)
    else:
        preview_mid = out_frames[1] if len(out_frames) > 1 else out_frames[0]
        save_comparison(anim.frames[0], upscaled[0], preview_mid, compare_path)
    _emit(log_cb, f"已保存对比图: {compare_path.name}")

    outputs = _export_selected_formats(
        frames=out_frames,
        delays=out_delays,
        cfr_fps=cfr_fps,
        loop_count=anim.loop_count,
        has_alpha=anim.has_alpha,
        options=options,
        ffmpeg_path=ffmpeg_path,
        gifsicle_path=gifsicle_path,
        use_gifsicle=use_gifsicle,
        output_dir=output_dir,
        stem=stem,
        progress_cb=progress_cb,
        log_cb=log_cb,
    )
    _emit(progress_cb, 100, "全部处理完成")

    return PipelineResult(
        input_path=src,
        output_files=outputs,
        compare_path=compare_path,
        orig_size=(anim.width, anim.height),
        out_size=(out_w, out_h),
        orig_frames=len(anim.frames),
        out_frames=len(out_frames),
        duration_ms=total_out_ms,
        out_fps=actual_fps,
        loop_mode_used=loop_mode,
        has_alpha=anim.has_alpha,
    )
