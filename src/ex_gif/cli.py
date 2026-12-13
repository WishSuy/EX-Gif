from __future__ import annotations

import argparse
from pathlib import Path

from ex_gif.config import PRESETS, load_config
from ex_gif.core.models import RIFE_MODELS, UPSCALE_MODELS
from ex_gif.core.pipeline import EnhanceOptions, run_animation_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ex-gif",
        description="EX-Gif CLI: anime/general emoji super-resolution and 60fps frame interpolation.",
    )
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode.")
    parser.add_argument("--input", required=True, help="Input GIF/WebP/APNG or image.")
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="",
        help="Optional named preset.",
    )
    parser.add_argument(
        "--upscale-model",
        choices=list(UPSCALE_MODELS.keys()),
        default="",
        help="Upscale model ID.",
    )
    parser.add_argument(
        "--rife-model",
        choices=list(RIFE_MODELS.keys()),
        default="",
        help="RIFE interpolation model ID.",
    )
    parser.add_argument(
        "--device",
        default="",
        help="Compute device: cuda, cuda:0, cuda:1, or cpu (validated against hardware).",
    )
    parser.add_argument(
        "--precision",
        choices=["fp16", "bf16", "fp32"],
        default="",
        help="Inference precision (validated against hardware capabilities).",
    )
    parser.add_argument(
        "--tensor-core",
        action="store_true",
        default=None,
        help="Enable Tensor Core / TF32 acceleration when supported.",
    )
    parser.add_argument("--target-fps", type=int, default=None, help="Target fps (0 = multiplier).")
    parser.add_argument("--multiplier", type=int, default=None, help="Integer frame multiplier.")
    parser.add_argument("--scale", type=float, default=None, help="Spatial upscale factor.")
    parser.add_argument(
        "--loop-mode",
        choices=["auto", "seamless", "cut"],
        default="auto",
        help="Loop wrap handling.",
    )
    parser.add_argument(
        "--formats",
        default="",
        help="Comma-separated formats from: mp4,webp,hd_gif,emoji_gif,apng.",
    )
    parser.add_argument("--emoji-max-mb", type=float, default=None, help="Max emoji GIF size in MB.")
    parser.add_argument("--output-dir", default="", help="Output directory override.")
    parser.add_argument("--copy-to", default="", help="Optional copy destination directory.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary PNG frames.")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()
    preset = PRESETS[args.preset] if args.preset else PRESETS[config.default_preset]

    formats = (
        [f.strip() for f in args.formats.split(",") if f.strip()]
        if args.formats
        else list(preset.formats)
    )
    options = EnhanceOptions(
        target_fps=preset.target_fps if args.target_fps is None else args.target_fps,
        multiplier=preset.multiplier if args.multiplier is None else args.multiplier,
        scale=preset.scale if args.scale is None else args.scale,
        loop_mode=args.loop_mode,
        formats=formats,
        emoji_max_mb=config.emoji_max_mb if args.emoji_max_mb is None else args.emoji_max_mb,
        output_dir=Path(args.output_dir) if args.output_dir else Path(config.output_dir),
        copy_to=Path(args.copy_to) if args.copy_to else None,
        keep_temp=args.keep_temp,
        upscale_model_id=args.upscale_model or config.upscale_model_id,
        rife_model_id=args.rife_model or config.rife_model_id,
        device=args.device or config.device,
        precision=args.precision or config.precision,
        use_tensor_core=args.tensor_core,
    )

    res = run_animation_pipeline(
        args.input,
        options,
        config,
        log_cb=print,
    )

    print(
        f"Done: {res.orig_size} ({res.orig_frames}f) -> {res.out_size} "
        f"({res.out_frames}f @ {res.out_fps:.2f}fps, loop={res.loop_mode_used}, alpha={res.has_alpha})"
    )
    for k, p in res.output_files.items():
        print(f"  [{k}] {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0
