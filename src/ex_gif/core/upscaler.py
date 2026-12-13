from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from spandrel import ModelLoader

from ex_gif.core.errors import CancelledError
from ex_gif.core.io_utils import bleed_transparent_rgb


def resolve_torch_device(device_str: str) -> torch.device:
    req = (device_str or "").strip().lower()
    if req.startswith("cuda") and torch.cuda.is_available():
        if ":" in req:
            try:
                idx = int(req.split(":", 1)[1])
                if 0 <= idx < torch.cuda.device_count():
                    return torch.device(f"cuda:{idx}")
            except ValueError:
                pass
        return torch.device("cuda:0")
    return torch.device("cpu")


def resolve_torch_dtype(precision: str, device: torch.device) -> torch.dtype:
    p = (precision or "").strip().lower()
    if device.type != "cuda":
        return torch.float32
    if p == "bf16":
        return torch.bfloat16
    if p == "fp16":
        return torch.float16
    return torch.float32


def configure_cuda_backends(device: torch.device, use_tensor_core: bool) -> None:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(use_tensor_core)
        torch.backends.cudnn.allow_tf32 = bool(use_tensor_core)


def run_tiled_upscale(
    model: torch.nn.Module, img_t: torch.Tensor, tile_size: int = 512, overlap: int = 32
) -> torch.Tensor:
    """Run super-resolution directly or with overlapping tiles for large inputs."""
    _, _, h, w = img_t.shape
    if h * w <= 640 * 640:
        return model(img_t)

    scale = 4
    out = torch.zeros((1, 3, h * scale, w * scale), dtype=img_t.dtype, device=img_t.device)
    weights = torch.zeros_like(out)
    stride = tile_size - overlap

    ys = list(range(0, max(1, h - tile_size + 1), stride))
    if ys[-1] + tile_size < h:
        ys.append(max(0, h - tile_size))
    xs = list(range(0, max(1, w - tile_size + 1), stride))
    if xs[-1] + tile_size < w:
        xs.append(max(0, w - tile_size))

    for y0 in ys:
        y1 = min(y0 + tile_size, h)
        for x0 in xs:
            x1 = min(x0 + tile_size, w)
            tile_out = model(img_t[:, :, y0:y1, x0:x1])
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += tile_out
            weights[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] += 1.0
    return out / weights.clamp_min(1.0)


class AnimeUpscaler:
    """NVIDIA CUDA / CPU anime & general super-resolution wrapper with FP16/BF16 & Alpha support."""

    def __init__(
        self,
        model_path: Path | str,
        device: torch.device | str = "cuda",
        precision: str = "fp16",
        use_tensor_core: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"超分模型不存在: {self.model_path}")
        self.device = (
            device if isinstance(device, torch.device) else resolve_torch_device(device)
        )
        self.dtype = resolve_torch_dtype(precision, self.device)
        configure_cuda_backends(self.device, use_tensor_core)

        self.model = ModelLoader().load_from_file(self.model_path).eval().to(self.device, self.dtype)
        self._fp32_model: torch.nn.Module | None = None
        self._use_fp32_fallback: bool = False

    def _infer_rgb_with_fallback(self, rgb_img: Image.Image) -> Image.Image:
        arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self._use_fp32_fallback and self._fp32_model is not None:
            sr = run_tiled_upscale(self._fp32_model, tensor.float())
        else:
            sr = run_tiled_upscale(self.model, tensor.to(self.dtype))
            if self.dtype != torch.float32 and not torch.isfinite(sr).all():
                # Latch FP32 fallback for this model instance so later frames skip NaN overflow
                self._use_fp32_fallback = True
                if self._fp32_model is None:
                    self._fp32_model = (
                        ModelLoader().load_from_file(self.model_path).eval().to(self.device, torch.float32)
                    )
                sr = run_tiled_upscale(self._fp32_model, tensor.float())

        sr = sr.clamp(0.0, 1.0).float()
        sr_np = (sr.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(sr_np, mode="RGB")

    def upscale_frames(
        self,
        frames: list[Image.Image],
        target_scale: float = 2.0,
        target_size: tuple[int, int] | None = None,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[Image.Image]:
        """Upscale RGB or RGBA frames and Lanczos-resample to target even dimensions."""
        if not frames:
            return []
        if target_size is None:
            orig_w, orig_h = frames[0].size
            tw = round(orig_w * target_scale)
            th = round(orig_h * target_scale)
        else:
            tw, th = target_size
        tw += tw % 2
        th += th % 2

        upscaled: list[Image.Image] = []
        prev_arr: np.ndarray | None = None
        total = len(frames)

        with torch.inference_mode():
            for idx, frame in enumerate(frames):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("任务已取消")
                raw_arr = np.asarray(frame)
                if prev_arr is not None and np.array_equal(raw_arr, prev_arr):
                    upscaled.append(upscaled[-1])
                else:
                    prev_arr = raw_arr
                    is_rgba = frame.mode == "RGBA"
                    rgb_in = bleed_transparent_rgb(frame) if is_rgba else frame.convert("RGB")
                    sr_rgb = self._infer_rgb_with_fallback(rgb_in)
                    if sr_rgb.size != (tw, th):
                        sr_rgb = sr_rgb.resize((tw, th), Image.Resampling.LANCZOS)
                    if is_rgba:
                        alpha_sr = frame.getchannel("A").resize((tw, th), Image.Resampling.LANCZOS)
                        sr_rgb.putalpha(alpha_sr)
                    upscaled.append(sr_rgb)
                if progress_cb is not None:
                    progress_cb(idx + 1, total)

        return upscaled

    def close(self) -> None:
        """Release model weights and CUDA cache."""
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, "_fp32_model") and self._fp32_model is not None:
            del self._fp32_model
            self._fp32_model = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
