from __future__ import annotations

import math
import threading
from bisect import bisect_right
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ex_gif.core.errors import CancelledError
from ex_gif.core.upscaler import configure_cuda_backends, resolve_torch_device, resolve_torch_dtype


def split_delay(ms: int, k: int) -> list[int]:
    """Split frame delay (ms) into k multiples of 10ms, preferring >=20ms per sub-frame."""
    ticks = max(k, round(ms / 10.0))
    if ticks >= 2 * k:
        base, rem = divmod(ticks, k)
        parts = [base] * k
        order = sorted(range(k), key=lambda idx: abs(idx - (k - 1) / 2.0))
        for idx in order[:rem]:
            parts[idx] += 1
        return [p * 10 for p in parts]
    base, rem = divmod(ticks, k)
    parts = [base + (1 if i < rem else 0) for i in range(k)]
    return [max(10, p * 10) for p in parts]


def _pil_rgb_to_tensor(img: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device, dtype)


def _alpha_to_rgb_tensor(img: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    a = np.asarray(img.getchannel("A"), dtype=np.float32) / 255.0
    rgb = np.stack([a, a, a], axis=2)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, dtype)


def _tensor_to_rgb_array(tensor: torch.Tensor, w: int, h: int) -> np.ndarray:
    cropped = tensor[:, :, :h, :w].clamp(0.0, 1.0).float()
    return (cropped.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


class RifeInterpolator:
    """RIFE v4.26 / v4.26.heavy interpolator with FP16/BF16, scene-cut protection, and Alpha."""

    def __init__(
        self,
        model_path: Path | str,
        arch: str = "v4.26",
        device: torch.device | str = "cuda",
        precision: str = "fp16",
        use_tensor_core: bool = False,
        scene_cut_threshold: float = 32.0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"RIFE 模型不存在: {self.model_path}")
        self.arch = arch
        self.device = (
            device if isinstance(device, torch.device) else resolve_torch_device(device)
        )
        self.dtype = resolve_torch_dtype(precision, self.device)
        self.scene_cut_threshold = scene_cut_threshold
        configure_cuda_backends(self.device, use_tensor_core)

        if arch == "v4.26.heavy":
            from ex_gif.core.rife_arch.IFNet_HDv3_v4_26_heavy import Head, IFNet
        else:
            from ex_gif.core.rife_arch.IFNet_HDv3_v4_26 import Head, IFNet

        try:
            raw_sd = torch.load(self.model_path, map_location="cpu", weights_only=True)
        except Exception:
            raw_sd = torch.load(self.model_path, map_location="cpu", weights_only=False)

        state_dict = {(k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items()}
        encode_sd = {
            k.replace("encode.", "", 1): v
            for k, v in state_dict.items()
            if k.startswith("encode.")
        }

        self.flownet = IFNet(scale=1.0, ensemble=False)
        self.flownet.load_state_dict(state_dict, strict=False)
        self.flownet.eval().to(self.device, self.dtype)

        self.encode = Head()
        self.encode.load_state_dict(encode_sd, strict=True)
        self.encode.eval().to(self.device, self.dtype)

    def _compute_cut_limit(self, raw_arrays: list[np.ndarray]) -> float:
        if self.scene_cut_threshold <= 0 or len(raw_arrays) < 2:
            return float("inf")
        adj_mads = [
            float(np.abs(raw_arrays[i + 1][..., :3].astype(np.float32) - raw_arrays[i][..., :3].astype(np.float32)).mean())
            for i in range(len(raw_arrays) - 1)
        ]
        mean_adj = float(np.mean(adj_mads))
        return max(self.scene_cut_threshold, 2.8 * mean_adj)

    def _is_scene_cut(
        self, a: np.ndarray, b: np.ndarray, cut_limit: float
    ) -> bool:
        if cut_limit == float("inf"):
            return False
        mad = float(np.abs(b[..., :3].astype(np.float32) - a[..., :3].astype(np.float32)).mean())
        return mad > cut_limit

    def _prepare_context(self, frames: list[Image.Image]):
        w, h = frames[0].size
        has_alpha = frames[0].mode == "RGBA"
        modulo = 64
        pw = math.ceil(w / modulo) * modulo
        ph = math.ceil(h / modulo) * modulo
        padding = (0, pw - w, 0, ph - h)
        need_pad = any(p > 0 for p in padding)

        # Grid coordinates remain float32 as required by warplayer.warp()
        ten_flow_div = torch.tensor(
            [(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float32, device=self.device
        )
        ten_h = (
            torch.linspace(-1.0, 1.0, pw, dtype=torch.float32, device=self.device)
            .view(1, 1, 1, pw)
            .expand(-1, -1, ph, -1)
        )
        ten_v = (
            torch.linspace(-1.0, 1.0, ph, dtype=torch.float32, device=self.device)
            .view(1, 1, ph, 1)
            .expand(-1, -1, -1, pw)
        )
        backwarp_grid = torch.cat([ten_h, ten_v], 1)

        padded_rgb: list[torch.Tensor] = []
        feats_rgb: list[torch.Tensor] = []
        padded_alpha: list[torch.Tensor] = []
        feats_alpha: list[torch.Tensor] = []
        raw_arrays: list[np.ndarray] = []

        with torch.inference_mode():
            for idx, frame in enumerate(frames):
                arr = np.asarray(frame)
                raw_arrays.append(arr)
                if idx > 0 and np.array_equal(arr, raw_arrays[idx - 1]):
                    padded_rgb.append(padded_rgb[-1])
                    feats_rgb.append(feats_rgb[-1])
                    if has_alpha:
                        padded_alpha.append(padded_alpha[-1])
                        feats_alpha.append(feats_alpha[-1])
                    continue

                t_rgb = _pil_rgb_to_tensor(frame, self.device, self.dtype)
                if need_pad:
                    t_rgb = F.pad(t_rgb, padding, mode="replicate")
                padded_rgb.append(t_rgb)
                feats_rgb.append(self.encode(t_rgb))

                if has_alpha:
                    t_a = _alpha_to_rgb_tensor(frame, self.device, self.dtype)
                    if need_pad:
                        t_a = F.pad(t_a, padding, mode="replicate")
                    padded_alpha.append(t_a)
                    feats_alpha.append(self.encode(t_a))

        return (
            w,
            h,
            pw,
            ph,
            has_alpha,
            ten_flow_div,
            backwarp_grid,
            padded_rgb,
            feats_rgb,
            padded_alpha,
            feats_alpha,
            raw_arrays,
        )

    def _infer_pair(
        self,
        i: int,
        j: int,
        alpha_t: float,
        ctx,
    ) -> Image.Image:
        (
            w,
            h,
            pw,
            ph,
            has_alpha,
            ten_flow_div,
            backwarp_grid,
            padded_rgb,
            feats_rgb,
            padded_alpha,
            feats_alpha,
            _,
        ) = ctx
        timestep = torch.full((1, 1, ph, pw), alpha_t, dtype=self.dtype, device=self.device)
        mid_rgb = self.flownet(
            padded_rgb[i], padded_rgb[j], timestep, ten_flow_div, backwarp_grid, feats_rgb[i], feats_rgb[j]
        )
        rgb_np = _tensor_to_rgb_array(mid_rgb, w, h)
        if not has_alpha:
            return Image.fromarray(rgb_np, mode="RGB")

        mid_a = self.flownet(
            padded_alpha[i],
            padded_alpha[j],
            timestep,
            ten_flow_div,
            backwarp_grid,
            feats_alpha[i],
            feats_alpha[j],
        )
        a_np = _tensor_to_rgb_array(mid_a, w, h)[..., 0]
        rgba = np.dstack([rgb_np, a_np])
        return Image.fromarray(rgba, mode="RGBA")

    def interpolate_multiplier(
        self,
        frames: list[Image.Image],
        delays: list[int],
        multiplier: int,
        loop_mode: str,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
        cut_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Image.Image], list[int]]:
        """Interpolate each interval by fixed integer multiplier, guarding mid-clip cuts."""
        if multiplier <= 1 or len(frames) < 2:
            return frames, delays

        ctx = self._prepare_context(frames)
        raw_arrays = ctx[-1]
        cut_limit = self._compute_cut_limit(raw_arrays)
        pairs = [(i, i + 1) for i in range(len(frames) - 1)]
        if loop_mode == "seamless":
            pairs.append((len(frames) - 1, 0))

        out_frames: list[Image.Image] = []
        out_delays: list[int] = []
        total = len(pairs)

        with torch.inference_mode():
            for step, (idx0, idx1) in enumerate(pairs):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("任务已取消")
                sub_delays = split_delay(delays[idx0], multiplier)
                out_frames.append(frames[idx0])
                out_delays.append(sub_delays[0])

                same = np.array_equal(raw_arrays[idx0], raw_arrays[idx1])
                is_cut = (not same) and self._is_scene_cut(raw_arrays[idx0], raw_arrays[idx1], cut_limit)
                if is_cut and cut_cb is not None:
                    cut_cb(idx0, idx1)

                for m in range(1, multiplier):
                    t_val = m / multiplier
                    if same:
                        out_frames.append(frames[idx0])
                    elif is_cut:
                        out_frames.append(frames[idx0] if t_val < 0.5 else frames[idx1])
                    else:
                        out_frames.append(self._infer_pair(idx0, idx1, t_val, ctx))
                    out_delays.append(sub_delays[m])
                if progress_cb is not None:
                    progress_cb(step + 1, total)

            if loop_mode == "cut":
                out_frames.append(frames[-1])
                out_delays.append(delays[-1])

        return out_frames, out_delays

    def interpolate_target_fps(
        self,
        frames: list[Image.Image],
        delays: list[int],
        target_fps: int,
        loop_mode: str,
        progress_cb: Callable[[int, int], None] | None = None,
        cancel_event: threading.Event | None = None,
        cut_cb: Callable[[int, int], None] | None = None,
    ) -> list[Image.Image]:
        """Resample animation onto a constant target_fps timeline with scene-cut protection."""
        if len(frames) < 2:
            return frames

        starts = [0]
        for d in delays:
            starts.append(starts[-1] + d)
        total_ms = starts[-1]
        n_out = max(1, round(total_ms * target_fps / 1000.0))

        ctx = self._prepare_context(frames)
        raw_arrays = ctx[-1]
        cut_limit = self._compute_cut_limit(raw_arrays)
        cut_pairs: set[tuple[int, int]] = set()
        out_frames: list[Image.Image] = []
        n_src = len(frames)

        with torch.inference_mode():
            for k in range(n_out):
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("任务已取消")
                t_ms = k * (1000.0 / target_fps)
                i = min(max(0, bisect_right(starts, t_ms) - 1), n_src - 1)
                if i == n_src - 1 and loop_mode == "cut":
                    out_frames.append(frames[-1])
                else:
                    j = (i + 1) % n_src
                    alpha = (t_ms - starts[i]) / max(delays[i], 1)
                    if alpha < 1e-4 or np.array_equal(raw_arrays[i], raw_arrays[j]):
                        out_frames.append(frames[i])
                    elif self._is_scene_cut(raw_arrays[i], raw_arrays[j], cut_limit):
                        if (i, j) not in cut_pairs:
                            cut_pairs.add((i, j))
                            if cut_cb is not None:
                                cut_cb(i, j)
                        out_frames.append(frames[i] if alpha < 0.5 else frames[j])
                    else:
                        out_frames.append(self._infer_pair(i, j, alpha, ctx))
                if progress_cb is not None:
                    progress_cb(k + 1, n_out)

        return out_frames

    def close(self) -> None:
        """Release RIFE weights and CUDA cache."""
        if hasattr(self, "flownet") and self.flownet is not None:
            del self.flownet
            self.flownet = None
        if hasattr(self, "encode") and self.encode is not None:
            del self.encode
            self.encode = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
