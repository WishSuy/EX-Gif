from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from ex_gif.config import ASSETS_DIR, PROJECT_ROOT, AppConfig, load_config, save_config
from ex_gif.core.encoder import build_pts_expr, encode_apng, encode_webp
from ex_gif.core.hardware import build_hardware_profile, validate_execution_settings
from ex_gif.core.interpolator import split_delay
from ex_gif.core.io_utils import bleed_transparent_rgb, detect_loop_mode, load_animation
from ex_gif.core.models import _race_candidates, build_download_candidates
from ex_gif.server import StudioServer


def test_split_delay_preserves_sum_and_min():
    for ms in (70, 90, 100, 110, 130):
        parts = split_delay(ms, 3)
        assert len(parts) == 3
        assert sum(parts) == ms
        assert all(p >= 20 for p in parts)
        assert all(p % 10 == 0 for p in parts)


def test_build_pts_expr_for_various_lengths():
    assert build_pts_expr([0]) == "0"
    expr4 = build_pts_expr([0, 2, 5, 7])
    assert "lte(N\\," in expr4
    assert "7" in expr4
    expr52 = build_pts_expr(list(range(0, 520, 10)))
    assert "510" in expr52


def test_detect_loop_mode_seamless_vs_cut():
    seamless_frames = []
    for i in range(12):
        arr = np.full((48, 48, 3), 20, dtype=np.uint8)
        cx = int(round(24 + 10 * np.cos(2 * np.pi * i / 12)))
        cy = int(round(24 + 10 * np.sin(2 * np.pi * i / 12)))
        arr[cy - 4 : cy + 5, cx - 4 : cx + 5] = 220
        seamless_frames.append(Image.fromarray(arr, mode="RGB"))
    mode_s, _, _ = detect_loop_mode(seamless_frames, "auto")
    assert mode_s == "seamless"

    cut_frames = [
        Image.fromarray(np.full((32, 32, 3), i * 25, dtype=np.uint8), mode="RGB")
        for i in range(6)
    ]
    mode_c, _, _ = detect_loop_mode(cut_frames, "auto")
    assert mode_c == "cut"


def test_hardware_profiles_matrix():
    # 1. RTX 4090 (8.9): CUDA + TC + FP16 + BF16, no MPS
    rtx40 = build_hardware_profile(
        gpu_name="NVIDIA GeForce RTX 4090", vram_mb=24576, compute_cap=(8, 9), platform_name="win32"
    )
    assert "mps" not in rtx40.devices
    assert rtx40.devices["cuda"]["available"] is True
    assert rtx40.tensor_core["available"] is True
    assert rtx40.tensor_core["tf32_available"] is True
    assert rtx40.precisions["fp16"]["available_cuda"] is True
    assert rtx40.precisions["bf16"]["available_cuda"] is True
    assert rtx40.recommended == {"device": "cuda:0", "precision": "fp16", "use_tensor_core": True}

    # 2. RTX 2060 (7.5 RTX): CUDA + TC + FP16, NO BF16
    rtx20 = build_hardware_profile(
        gpu_name="NVIDIA GeForce RTX 2060", vram_mb=6144, compute_cap=(7, 5), platform_name="win32"
    )
    assert rtx20.tensor_core["available"] is True
    assert rtx20.tensor_core["tf32_available"] is False
    assert rtx20.precisions["bf16"]["available_cuda"] is False
    assert rtx20.recommended == {"device": "cuda:0", "precision": "fp16", "use_tensor_core": True}

    # 3. GTX 1660 Ti (7.5 GTX): CUDA + FP32 recommended, FP16 manual with warning, NO TC, NO BF16
    gtx16 = build_hardware_profile(
        gpu_name="NVIDIA GeForce GTX 1660 Ti", vram_mb=6144, compute_cap=(7, 5), platform_name="win32"
    )
    assert gtx16.devices["cuda"]["available"] is True
    assert gtx16.tensor_core["available"] is False
    assert gtx16.precisions["fp16"]["available_cuda"] is True
    assert "Tensor Core" in gtx16.precisions["fp16"]["warn_cuda"]
    assert gtx16.precisions["bf16"]["available_cuda"] is False
    assert gtx16.recommended == {"device": "cuda:0", "precision": "fp32", "use_tensor_core": False}
    assert validate_execution_settings(gtx16, "cuda", "bf16", True) == ("cuda:0", "fp32", False)

    # 4. Multi-GPU setup: GPU 0 RTX 4090 + GPU 1 GTX 1660 Ti (each GPU gates independently)
    multi = build_hardware_profile(
        gpus=[
            ("NVIDIA GeForce RTX 4090", 24576, (8, 9)),
            ("NVIDIA GeForce GTX 1660 Ti", 6144, (7, 5)),
        ],
        platform_name="win32",
    )
    assert len(multi.gpus) == 2
    assert validate_execution_settings(multi, "cuda:0", "bf16", True) == ("cuda:0", "bf16", True)
    assert validate_execution_settings(multi, "cuda:1", "bf16", True) == ("cuda:1", "fp32", False)
    assert validate_execution_settings(multi, "cuda:1", "fp16", True) == ("cuda:1", "fp16", False)
    assert validate_execution_settings(multi, "cpu", "fp16", True) == ("cpu", "fp32", False)

    # 5. GTX 1060 (6.1 Pascal): CUDA + FP32 recommended, NO TC
    gtx10 = build_hardware_profile(
        gpu_name="NVIDIA GeForce GTX 1060", vram_mb=6144, compute_cap=(6, 1), platform_name="win32"
    )
    assert gtx10.tensor_core["available"] is False
    assert gtx10.recommended == {"device": "cuda:0", "precision": "fp32", "use_tensor_core": False}
    assert "Pascal" in gtx10.precisions["fp16"]["warn_cuda"]

    # 6. CPU-only
    cpu_only = build_hardware_profile(gpu_name="CPU", vram_mb=0, compute_cap=None, platform_name="win32")
    assert cpu_only.devices["cuda"]["available"] is False
    assert cpu_only.precisions["fp16"]["available_cpu"] is False
    assert cpu_only.precisions["bf16"]["available_cpu"] is False
    assert cpu_only.recommended == {"device": "cpu", "precision": "fp32", "use_tensor_core": False}
    assert validate_execution_settings(cpu_only, "cuda", "fp16", True) == ("cpu", "fp32", False)


def test_alpha_bleeding_and_transparent_export(tmp_path: Path):
    f0 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    f1 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    for y in range(10, 22):
        for x in range(10, 22):
            f0.putpixel((x, y), (255, 80, 120, 255))
            f1.putpixel((x + 1, y), (255, 80, 120, 255))

    bled = bleed_transparent_rgb(f0)
    assert bled.mode == "RGB"
    # Transparent pixel adjacent to foreground should absorb foreground pink rather than stay black
    r, g, b = bled.getpixel((9, 15))
    assert r > 200 and b > 90

    webp_out = tmp_path / "alpha.webp"
    apng_out = tmp_path / "alpha.apng"
    encode_webp([f0, f1], [50, 50], 0, webp_out)
    encode_apng([f0, f1], [50, 50], 0, apng_out)

    loaded_w = load_animation(webp_out, preserve_alpha=True)
    loaded_a = load_animation(apng_out, preserve_alpha=True)
    assert loaded_w.has_alpha is True and len(loaded_w.frames) == 2
    assert loaded_a.has_alpha is True and len(loaded_a.frames) == 2
    assert loaded_a.frames[0].getpixel((0, 0))[3] == 0
    assert loaded_a.frames[0].getpixel((15, 15))[3] == 255


def test_config_roundtrip(tmp_path: Path):
    cfg_path = tmp_path / "cfg.json"
    out_dir = str(tmp_path / "output")
    cfg = AppConfig(
        output_dir=out_dir,
        emoji_max_mb=4.5,
        copy_to_desktop=True,
        hardware_initialized=True,
        device="cuda",
        precision="fp16",
        upscale_model_id="ultrasharp_4x",
        rife_model_id="rife_v4_26_heavy",
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path, auto_init_hardware=False)
    assert loaded.output_dir == out_dir
    assert loaded.emoji_max_mb == 4.5
    assert loaded.upscale_model_id == "ultrasharp_4x"
    assert loaded.rife_model_id == "rife_v4_26_heavy"


def test_icon_and_shortcut_assets():
    assert (ASSETS_DIR / "ex_gif.png").exists()
    assert (ASSETS_DIR / "ex_gif.ico").exists()


def test_studio_server_api(tmp_path: Path):
    srv = StudioServer(AppConfig(output_dir=str(tmp_path / "output")))
    base = srv.start()
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            assert "EX-Gif Studio" in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/api/bootstrap", timeout=5) as r:
            assert r.status == 200
            boot = json.loads(r.read().decode("utf-8"))
            assert boot["version"] == "1.0.0"
            assert "hardware" in boot
            assert "models" in boot
            assert len(boot["models"]["upscale"]) == 5
            assert len(boot["models"]["rife"]) == 2
            assert "gifsicle_available" in boot
            assert "tools" in boot
            assert "ffmpeg" in boot["tools"] and "gifsicle" in boot["tools"]
            assert "download_mirror" in boot["config"]
            assert "setup_prompt_dismissed" in boot["config"]

        with urllib.request.urlopen(f"{base}/api/gallery", timeout=5) as r:
            assert r.status == 200
            assert "items" in json.loads(r.read().decode("utf-8"))

        # Test disguised GIF (.jpg extension) detection via magic bytes
        disguised_gif = tmp_path / "demo.jpg"
        f0 = Image.new("RGB", (32, 32), (240, 80, 120))
        f1 = Image.new("RGB", (32, 32), (80, 180, 240))
        f0.save(disguised_gif, format="GIF", save_all=True, append_images=[f1], duration=[60, 60], loop=0)

        req = urllib.request.Request(
            f"{base}/api/files/add",
            data=json.dumps({"paths": [str(disguised_gif)]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert len(data["files"]) == 1
            entry = data["files"][0]
            assert entry["format"] == "GIF"
            assert entry["frames"] == 2

        # Test HTTP Range streaming on MP4 asset
        dummy_mp4 = tmp_path / "sample.mp4"
        dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypisom" + (b"\x00" * 2036))
        url = srv.state.media_url(dummy_mp4)
        req = urllib.request.Request(f"{base}{url}", headers={"Range": "bytes=0-1023"})
        with urllib.request.urlopen(req, timeout=5) as mr:
            assert mr.status == 206
            assert len(mr.read()) == 1024
            assert mr.headers.get("Content-Type") == "video/mp4"
    finally:
        srv.stop()


def test_download_mirror_candidates():
    gh_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
    auto_gh = build_download_candidates(gh_url, mirror_mode="auto")
    assert [label for label, _ in auto_gh] == [
        "gh-proxy.org 加速",
        "hk.gh-proxy.org 加速",
        "cdn.gh-proxy.org 加速",
        "gh-proxy.com 加速",
        "GitHub 官方直连",
    ]
    assert auto_gh[0][1].startswith("https://gh-proxy.org/https://github.com/")
    assert auto_gh[-1][1] == gh_url

    direct_gh = build_download_candidates(gh_url, mirror_mode="direct")
    assert direct_gh == [("GitHub 官方直连", gh_url)]

    custom_gh = build_download_candidates(
        gh_url, mirror_mode="custom", custom_gh_proxy="https://my-proxy.example/"
    )
    assert custom_gh == [
        ("自定义加速源", f"https://my-proxy.example/{gh_url}"),
        ("GitHub 官方直连", gh_url),
    ]

    hf_url = "https://huggingface.co/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"
    auto_hf = build_download_candidates(hf_url, mirror_mode="auto")
    assert auto_hf == [
        ("HF-Mirror 国内加速", "https://hf-mirror.com/Kim2091/UltraSharp/resolve/main/4x-UltraSharp.pth"),
        ("HuggingFace 官方直连", hf_url),
    ]
    assert build_download_candidates(hf_url, mirror_mode="direct") == [("HuggingFace 官方直连", hf_url)]


def test_race_candidates_promotes_reachable_mirror():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    class _HeadHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", "123")
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _HeadHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        candidates = [
            ("Dead 1", "http://127.0.0.1:1/dead"),
            ("Alive", f"http://127.0.0.1:{port}/ok"),
        ]
        raced = _race_candidates(candidates, timeout=2.0)
        assert raced[0][0] == "Alive"
        assert raced[1][0] == "Dead 1"
    finally:
        srv.shutdown()
        srv.server_close()
