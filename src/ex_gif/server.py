from __future__ import annotations

import json
import mimetypes
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image

from ex_gif import __version__
from ex_gif.config import ASSETS_DIR, PRESETS, PROJECT_ROOT, AppConfig, load_config, save_config
from ex_gif.core.errors import CancelledError
from ex_gif.core.hardware import detect_hardware_fast, validate_execution_settings
from ex_gif.core.io_utils import read_webp_anmf_durations
from ex_gif.core.models import (
    RIFE_MODELS,
    TOOL_SPECS,
    UPSCALE_MODELS,
    download_model,
    download_tool,
    is_model_installed,
    probe_download_mirrors,
    serialize_catalog,
)

WEB_DIR = Path(__file__).resolve().parent / "web"

_ARTIFACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("mp4", re.compile(r"^(.+)_(?:\d+fps|\d+x_HD)\.mp4$", re.IGNORECASE)),
    ("webp", re.compile(r"^(.+)_(?:\d+fps|\d+x_HD)\.webp$", re.IGNORECASE)),
    ("apng", re.compile(r"^(.+)_(?:\d+fps|\d+x)_HD\.apng$", re.IGNORECASE)),
    ("emoji_gif", re.compile(r"^(.+)_(?:\d+fps|\d+x)_emoji\.gif$", re.IGNORECASE)),
    ("hd_gif", re.compile(r"^(.+)_(?:\d+fps|\d+x)_HD\.gif$", re.IGNORECASE)),
    ("compare", re.compile(r"^(.+)_compare\.png$", re.IGNORECASE)),
]


def _sniff_mime(path: Path) -> str:
    """Detect real MIME type by magic bytes (handles GIFs disguised as .jpg)."""
    try:
        head = path.read_bytes()[:16]
    except OSError:
        head = b""
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "video/mp4"
    if path.suffix.lower() == ".apng":
        return "image/apng"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _probe_media_fast(path: Path) -> dict[str, Any]:
    """Read dimensions, frame count, duration, and alpha hint without full decode."""
    stat = path.stat()
    ext = path.suffix.lower()
    mime = _sniff_mime(path)
    info: dict[str, Any] = {
        "file_size": stat.st_size,
        "mtime": stat.st_mtime,
        "format": "APNG" if ext == ".apng" else mime.split("/")[-1].upper(),
        "width": 0,
        "height": 0,
        "frames": 1,
        "duration_ms": 0,
        "fps": 0.0,
        "has_alpha": False,
    }
    if mime == "video/mp4" or ext == ".mp4":
        info["format"] = "MP4"
        return info

    try:
        with Image.open(path) as im:
            info["width"], info["height"] = im.size
            info["has_alpha"] = bool(
                im.mode in ("RGBA", "LA")
                or (im.mode == "P" and "transparency" in im.info)
            )
            n_frames = max(1, getattr(im, "n_frames", 1))
            info["frames"] = n_frames
            if mime == "image/webp" and n_frames > 1:
                durs = read_webp_anmf_durations(path)
                total_ms = sum(durs) if durs else 0
            elif n_frames > 1:
                total_ms = 0
                for idx in range(n_frames):
                    im.seek(idx)
                    total_ms += max(10, int(im.info.get("duration", 100) or 100))
            else:
                total_ms = 0
            info["duration_ms"] = total_ms
            if n_frames > 1 and total_ms > 0:
                info["fps"] = round(n_frames * 1000.0 / total_ms, 2)
    except Exception:
        pass
    return info


class StudioState:
    """Thread-safe shared backend state for media tokens, SSE clients, models, and jobs."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self._lock = threading.Lock()
        self._path_to_token: dict[Path, str] = {}
        self._token_to_path: dict[str, Path] = {}
        self._sse_queues: set[queue.Queue[str]] = set()
        self._job_running = False
        self._cancel_event: threading.Event | None = None
        self._downloading_models: set[str] = set()
        self._downloading_tools: set[str] = set()
        self._batch_downloading = False

    def register_media(self, path: Path | str) -> str:
        resolved = Path(path).resolve()
        with self._lock:
            tok = self._path_to_token.get(resolved)
            if tok is None:
                tok = uuid.uuid4().hex[:12]
                self._path_to_token[resolved] = tok
                self._token_to_path[tok] = resolved
            return tok

    def resolve_media(self, token: str) -> Path | None:
        with self._lock:
            return self._token_to_path.get(token)

    def media_url(self, path: Path | str) -> str:
        return f"/api/media/{self.register_media(path)}"

    def add_sse_client(self) -> queue.Queue[str]:
        q: queue.Queue[str] = queue.Queue(maxsize=256)
        with self._lock:
            self._sse_queues.add(q)
        return q

    def remove_sse_client(self, q: queue.Queue[str]) -> None:
        with self._lock:
            self._sse_queues.discard(q)

    def broadcast(self, event_name: str, payload: dict[str, Any]) -> None:
        data = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        with self._lock:
            clients = list(self._sse_queues)
        for q in clients:
            try:
                q.put_nowait(data)
            except queue.Full:
                pass

    def serialize_file_entry(self, path: Path) -> dict[str, Any]:
        meta = _probe_media_fast(path)
        return {
            "id": self.register_media(path),
            "path": str(path),
            "name": path.name,
            "url": self.media_url(path),
            **meta,
        }

    def serialize_result(self, res: Any) -> dict[str, Any]:
        outputs: dict[str, dict[str, Any]] = {}
        for key, p in res.output_files.items():
            if p.exists():
                outputs[key] = self.serialize_file_entry(p)
        compare = (
            self.serialize_file_entry(res.compare_path)
            if res.compare_path and res.compare_path.exists()
            else None
        )
        return {
            "input_path": str(res.input_path),
            "outputs": outputs,
            "compare": compare,
            "orig_size": list(res.orig_size),
            "out_size": list(res.out_size),
            "orig_frames": res.orig_frames,
            "out_frames": res.out_frames,
            "duration_ms": res.duration_ms,
            "out_fps": round(res.out_fps, 2),
            "loop_mode_used": res.loop_mode_used,
            "has_alpha": bool(getattr(res, "has_alpha", False)),
        }

    def build_gallery(self) -> list[dict[str, Any]]:
        out_dir = Path(self.config.output_dir)
        if not out_dir.exists():
            return []

        groups: dict[str, dict[str, Any]] = {}
        for item in out_dir.iterdir():
            if not item.is_file() or item.name.startswith("."):
                continue
            matched_kind = None
            matched_stem = None
            for kind, pat in _ARTIFACT_PATTERNS:
                m = pat.match(item.name)
                if m:
                    matched_kind = kind
                    matched_stem = m.group(1)
                    break
            if not matched_kind or not matched_stem:
                continue
            grp = groups.setdefault(
                matched_stem,
                {"stem": matched_stem, "updated_at": 0.0, "variants": {}},
            )
            entry = self.serialize_file_entry(item)
            grp["variants"][matched_kind] = entry
            grp["updated_at"] = max(grp["updated_at"], float(entry["mtime"]))

        items = sorted(groups.values(), key=lambda g: g["updated_at"], reverse=True)
        for grp in items:
            variants = grp["variants"]
            for pref in ("webp", "apng", "emoji_gif", "hd_gif", "mp4", "compare"):
                if pref in variants:
                    grp["primary_kind"] = pref
                    grp["primary"] = variants[pref]
                    break
        return [g for g in items if "primary" in g]

    def build_bootstrap(self, force_hw_refresh: bool = False) -> dict[str, Any]:
        hw = detect_hardware_fast(force_refresh=force_hw_refresh)
        cfg = self.config
        dev, prec, tc = validate_execution_settings(hw, cfg.device, cfg.precision, cfg.use_tensor_core)
        cfg.device, cfg.precision, cfg.use_tensor_core = dev, prec, tc
        ffmpeg_ok = bool(cfg.ffmpeg_path and Path(cfg.ffmpeg_path).is_file())
        gifsicle_ok = bool(cfg.gifsicle_path and Path(cfg.gifsicle_path).is_file())

        return {
            "version": __version__,
            "has_cuda": hw.has_cuda,
            "gpu_name": hw.gpu_name,
            "hardware": hw.to_dict(),
            "models": serialize_catalog(cfg.models_dir),
            "tools": {
                "ffmpeg": {
                    "id": "ffmpeg",
                    "name": TOOL_SPECS["ffmpeg"].name,
                    "size_mb": TOOL_SPECS["ffmpeg"].size_mb,
                    "description": TOOL_SPECS["ffmpeg"].description,
                    "installed": ffmpeg_ok,
                    "path": cfg.ffmpeg_path,
                },
                "gifsicle": {
                    "id": "gifsicle",
                    "name": TOOL_SPECS["gifsicle"].name,
                    "size_mb": TOOL_SPECS["gifsicle"].size_mb,
                    "description": TOOL_SPECS["gifsicle"].description,
                    "installed": gifsicle_ok,
                    "path": cfg.gifsicle_path,
                },
            },
            "gifsicle_available": gifsicle_ok,
            "job_running": self._job_running,
            "config": {
                "models_dir": cfg.models_dir,
                "ffmpeg_path": cfg.ffmpeg_path,
                "gifsicle_path": cfg.gifsicle_path,
                "output_dir": cfg.output_dir,
                "default_preset": cfg.default_preset,
                "emoji_max_mb": cfg.emoji_max_mb,
                "copy_to_desktop": cfg.copy_to_desktop,
                "device": cfg.device,
                "precision": cfg.precision,
                "use_tensor_core": cfg.use_tensor_core,
                "upscale_model_id": cfg.upscale_model_id,
                "rife_model_id": cfg.rife_model_id,
                "scene_cut_protect": cfg.scene_cut_protect,
                "preserve_alpha": cfg.preserve_alpha,
                "use_gifsicle": cfg.use_gifsicle,
                "download_mirror": cfg.download_mirror,
                "custom_gh_proxy": cfg.custom_gh_proxy,
                "setup_prompt_dismissed": cfg.setup_prompt_dismissed,
                "exists": {
                    "models_dir": Path(cfg.models_dir).exists(),
                    "ffmpeg_path": ffmpeg_ok,
                    "gifsicle_path": gifsicle_ok,
                    "output_dir": Path(cfg.output_dir).exists(),
                },
            },
            "presets": [
                {
                    "key": p.key,
                    "label": p.label,
                    "description": p.description,
                    "target_fps": p.target_fps,
                    "multiplier": p.multiplier,
                    "scale": p.scale,
                    "formats": list(p.formats),
                }
                for p in PRESETS.values()
            ],
            "gallery": self.build_gallery(),
        }

    def start_model_download(self, model_id: str) -> tuple[bool, str]:
        spec = UPSCALE_MODELS.get(model_id) or RIFE_MODELS.get(model_id)
        if spec is None or not spec.download_url:
            return False, f"未知或无需下载的模型: {model_id}"
        with self._lock:
            if model_id in self._downloading_models:
                return False, "该模型正在下载中"
            self._downloading_models.add(model_id)

        def _dl() -> None:
            try:
                last_pct = -1
                last_src = ""
                last_emit = 0.0

                def _on_prog(done: int, total: int, source: str = "") -> None:
                    nonlocal last_pct, last_src, last_emit
                    pct = int(done * 100 / total) if total > 0 else 0
                    now = time.monotonic()
                    if pct != last_pct or source != last_src or (now - last_emit) >= 0.35:
                        last_pct = pct
                        last_src = source
                        last_emit = now
                        self.broadcast(
                            "model_progress",
                            {"id": model_id, "done": done, "total": total, "percent": pct, "source": source},
                        )

                _, src_used = download_model(
                    spec,
                    self.config.models_dir,
                    progress_cb=_on_prog,
                    mirror_mode=self.config.download_mirror,
                    custom_gh_proxy=self.config.custom_gh_proxy,
                )
                self.broadcast(
                    "model_done",
                    {
                        "id": model_id,
                        "name": spec.name,
                        "source": src_used,
                        "models": serialize_catalog(self.config.models_dir),
                    },
                )
            except Exception as exc:
                self.broadcast("model_error", {"id": model_id, "error": str(exc)})
            finally:
                with self._lock:
                    self._downloading_models.discard(model_id)

        threading.Thread(target=_dl, daemon=True).start()
        return True, "开始下载"

    def start_tool_download(self, tool_id: str) -> tuple[bool, str]:
        spec = TOOL_SPECS.get(tool_id)
        if spec is None:
            return False, f"未知工具: {tool_id}"
        with self._lock:
            if tool_id in self._downloading_tools:
                return False, "该工具正在下载中"
            self._downloading_tools.add(tool_id)

        def _dl() -> None:
            try:
                last_pct = -1
                last_src = ""
                last_emit = 0.0

                def _on_prog(done: int, total: int, source: str = "") -> None:
                    nonlocal last_pct, last_src, last_emit
                    pct = int(done * 100 / total) if total > 0 else 0
                    now = time.monotonic()
                    if pct != last_pct or source != last_src or (now - last_emit) >= 0.35:
                        last_pct = pct
                        last_src = source
                        last_emit = now
                        self.broadcast(
                            "tool_progress",
                            {"id": tool_id, "done": done, "total": total, "percent": pct, "source": source},
                        )

                exe_path, src_used = download_tool(
                    tool_id,
                    PROJECT_ROOT / "bin",
                    progress_cb=_on_prog,
                    mirror_mode=self.config.download_mirror,
                    custom_gh_proxy=self.config.custom_gh_proxy,
                )
                if tool_id == "ffmpeg":
                    self.config.ffmpeg_path = str(exe_path)
                elif tool_id == "gifsicle":
                    self.config.gifsicle_path = str(exe_path)
                save_config(self.config)
                boot = self.build_bootstrap()
                self.broadcast(
                    "tool_done",
                    {
                        "id": tool_id,
                        "name": spec.name,
                        "path": str(exe_path),
                        "source": src_used,
                        "bootstrap": boot,
                    },
                )
            except Exception as exc:
                self.broadcast("tool_error", {"id": tool_id, "error": str(exc)})
            finally:
                with self._lock:
                    self._downloading_tools.discard(tool_id)

        threading.Thread(target=_dl, daemon=True).start()
        return True, "开始下载"

    def start_download_all(self) -> tuple[bool, str]:
        missing_tools: list[str] = []
        if not (self.config.ffmpeg_path and Path(self.config.ffmpeg_path).is_file()):
            missing_tools.append("ffmpeg")
        if not (self.config.gifsicle_path and Path(self.config.gifsicle_path).is_file()):
            missing_tools.append("gifsicle")

        missing_models = [
            s
            for s in (*UPSCALE_MODELS.values(), *RIFE_MODELS.values())
            if s.arch != "none" and not is_model_installed(s, self.config.models_dir)
        ]

        if not missing_tools and not missing_models:
            return False, "所有模型与工具均已安装完整"

        with self._lock:
            if self._batch_downloading:
                return False, "批量下载任务正在进行中"
            self._batch_downloading = True

        def _batch() -> None:
            ok_count = 0
            fail_count = 0
            try:
                for tid in missing_tools:
                    spec = TOOL_SPECS[tid]
                    with self._lock:
                        if tid in self._downloading_tools:
                            continue
                        self._downloading_tools.add(tid)
                    try:
                        last_pct = -1
                        last_src = ""
                        last_emit = 0.0

                        def _on_tprog(done: int, total: int, source: str = "", _tid=tid) -> None:
                            nonlocal last_pct, last_src, last_emit
                            pct = int(done * 100 / total) if total > 0 else 0
                            now = time.monotonic()
                            if pct != last_pct or source != last_src or (now - last_emit) >= 0.35:
                                last_pct = pct
                                last_src = source
                                last_emit = now
                                self.broadcast(
                                    "tool_progress",
                                    {"id": _tid, "done": done, "total": total, "percent": pct, "source": source},
                                )

                        exe_path, src_used = download_tool(
                            tid,
                            PROJECT_ROOT / "bin",
                            progress_cb=_on_tprog,
                            mirror_mode=self.config.download_mirror,
                            custom_gh_proxy=self.config.custom_gh_proxy,
                        )
                        if tid == "ffmpeg":
                            self.config.ffmpeg_path = str(exe_path)
                        elif tid == "gifsicle":
                            self.config.gifsicle_path = str(exe_path)
                        save_config(self.config)
                        self.broadcast(
                            "tool_done",
                            {
                                "id": tid,
                                "name": spec.name,
                                "path": str(exe_path),
                                "source": src_used,
                                "bootstrap": self.build_bootstrap(),
                            },
                        )
                        ok_count += 1
                    except Exception as exc:
                        fail_count += 1
                        self.broadcast("tool_error", {"id": tid, "error": str(exc)})
                    finally:
                        with self._lock:
                            self._downloading_tools.discard(tid)

                for spec in missing_models:
                    with self._lock:
                        if spec.id in self._downloading_models:
                            continue
                        self._downloading_models.add(spec.id)
                    try:
                        last_pct = -1
                        last_src = ""
                        last_emit = 0.0

                        def _on_mprog(done: int, total: int, source: str = "", _mid=spec.id) -> None:
                            nonlocal last_pct, last_src, last_emit
                            pct = int(done * 100 / total) if total > 0 else 0
                            now = time.monotonic()
                            if pct != last_pct or source != last_src or (now - last_emit) >= 0.35:
                                last_pct = pct
                                last_src = source
                                last_emit = now
                                self.broadcast(
                                    "model_progress",
                                    {"id": _mid, "done": done, "total": total, "percent": pct, "source": source},
                                )

                        _, src_used = download_model(
                            spec,
                            self.config.models_dir,
                            progress_cb=_on_mprog,
                            mirror_mode=self.config.download_mirror,
                            custom_gh_proxy=self.config.custom_gh_proxy,
                        )
                        self.broadcast(
                            "model_done",
                            {
                                "id": spec.id,
                                "name": spec.name,
                                "source": src_used,
                                "models": serialize_catalog(self.config.models_dir),
                            },
                        )
                        ok_count += 1
                    except Exception as exc:
                        fail_count += 1
                        self.broadcast("model_error", {"id": spec.id, "error": str(exc)})
                    finally:
                        with self._lock:
                            self._downloading_models.discard(spec.id)
            finally:
                with self._lock:
                    self._batch_downloading = False
                self.broadcast(
                    "setup_all_done",
                    {
                        "ok_count": ok_count,
                        "fail_count": fail_count,
                        "bootstrap": self.build_bootstrap(),
                    },
                )

        threading.Thread(target=_batch, daemon=True).start()
        return True, "开始一键下载全部缺失项"

    def start_job(self, files: list[str], opts_dict: dict[str, Any]) -> bool:
        with self._lock:
            if self._job_running:
                return False
            self._job_running = True
            self._cancel_event = threading.Event()

        cancel_event = self._cancel_event
        resolved_files = [Path(f).resolve() for f in files]
        copy_to_raw = opts_dict.get("copy_to") or (
            str(Path.home() / "Desktop") if opts_dict.get("copy_to_desktop") else ""
        )

        def _worker() -> None:
            results: list[dict[str, Any]] = []
            total = max(1, len(resolved_files))
            try:
                self.broadcast("progress", {"percent": 1, "stage": "正在加载 AI 推理引擎..."})
                from ex_gif.core.pipeline import EnhanceOptions, run_animation_pipeline

                options = EnhanceOptions(
                    target_fps=int(opts_dict.get("target_fps", 60)),
                    multiplier=int(opts_dict.get("multiplier", 3)),
                    scale=float(opts_dict.get("scale", 2.0)),
                    loop_mode=str(opts_dict.get("loop_mode", "auto")),
                    formats=list(opts_dict.get("formats", ["mp4", "webp", "emoji_gif"])),
                    emoji_max_mb=float(opts_dict.get("emoji_max_mb", self.config.emoji_max_mb)),
                    output_dir=Path(opts_dict.get("output_dir") or self.config.output_dir),
                    copy_to=Path(copy_to_raw) if copy_to_raw else None,
                    upscale_model_id=opts_dict.get("upscale_model_id") or self.config.upscale_model_id,
                    rife_model_id=opts_dict.get("rife_model_id") or self.config.rife_model_id,
                    device=opts_dict.get("device") or self.config.device,
                    precision=opts_dict.get("precision") or self.config.precision,
                    use_tensor_core=opts_dict.get("use_tensor_core"),
                    scene_cut_protect=opts_dict.get("scene_cut_protect"),
                    preserve_alpha=opts_dict.get("preserve_alpha"),
                    use_gifsicle=opts_dict.get("use_gifsicle"),
                )
                for idx, path in enumerate(resolved_files):
                    if cancel_event.is_set():
                        raise CancelledError("任务已取消")
                    self.broadcast(
                        "log",
                        {"message": f"=== [{idx + 1}/{total}] 开始处理: {path.name} ==="},
                    )

                    def _on_progress(pct: int, stage: str) -> None:
                        overall = int((idx * 100 + pct) / total)
                        self.broadcast(
                            "progress",
                            {"percent": overall, "stage": f"[{idx + 1}/{total}] {stage}"},
                        )

                    def _on_log(msg: str) -> None:
                        self.broadcast("log", {"message": msg})

                    res = run_animation_pipeline(
                        path,
                        options,
                        self.config,
                        progress_cb=_on_progress,
                        log_cb=_on_log,
                        cancel_event=cancel_event,
                    )

                    ser = self.serialize_result(res)
                    results.append(ser)
                    self.broadcast("item_done", {"result": ser, "index": idx, "total": total})

                self.broadcast(
                    "all_done",
                    {"results": results, "gallery": self.build_gallery()},
                )
            except CancelledError as exc:
                self.broadcast("error", {"message": str(exc), "cancelled": True})
            except Exception as exc:
                self.broadcast(
                    "error",
                    {"message": f"{type(exc).__name__}: {exc}", "cancelled": False},
                )
            finally:
                with self._lock:
                    self._job_running = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def cancel_job(self) -> bool:
        with self._lock:
            if not self._job_running or self._cancel_event is None:
                return False
            self._cancel_event.set()
        self.broadcast("log", {"message": "正在请求取消当前任务..."})
        return True


def _make_handler(state: StudioState):
    class StudioRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, mime: str) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            total = path.stat().st_size
            range_hdr = self.headers.get("Range")
            start, end = 0, total - 1
            status = HTTPStatus.OK

            if range_hdr and range_hdr.startswith("bytes=") and total > 0:
                spec = range_hdr[6:].split(",")[0].strip()
                parts = spec.split("-", 1)
                if parts[0]:
                    start = int(parts[0])
                    end = int(parts[1]) if parts[1] else total - 1
                else:
                    suffix_len = int(parts[1])
                    start = max(0, total - suffix_len)
                    end = total - 1
                start = max(0, min(start, total - 1))
                end = max(start, min(end, total - 1))
                status = HTTPStatus.PARTIAL_CONTENT

            length = max(0, end - start + 1) if total > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            if length == 0:
                return
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            req_path = unquote(parsed.path)

            if req_path in ("/", "/index.html"):
                self._send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
                return
            if req_path == "/styles.css":
                self._send_file(WEB_DIR / "styles.css", "text/css; charset=utf-8")
                return
            if req_path == "/app.js":
                self._send_file(WEB_DIR / "app.js", "application/javascript; charset=utf-8")
                return
            if req_path.startswith("/assets/"):
                rel = req_path[len("/assets/") :]
                target = (ASSETS_DIR / rel).resolve()
                if ASSETS_DIR.resolve() in target.parents:
                    self._send_file(target, _sniff_mime(target))
                else:
                    self.send_error(HTTPStatus.FORBIDDEN)
                return

            if req_path.startswith("/api/media/"):
                token = req_path[len("/api/media/") :]
                media_path = state.resolve_media(token)
                if media_path is None or not media_path.exists():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    self._send_file(media_path, _sniff_mime(media_path))
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if req_path == "/api/bootstrap":
                self._send_json(HTTPStatus.OK, state.build_bootstrap())
                return

            if req_path == "/api/gallery":
                self._send_json(HTTPStatus.OK, {"items": state.build_gallery()})
                return

            if req_path == "/api/jobs/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = state.add_sse_client()
                try:
                    self.wfile.write(b": connected\n\n")
                    self.wfile.flush()
                    while True:
                        try:
                            msg = q.get(timeout=15.0)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    state.remove_sse_client(q)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            req_path = unquote(parsed.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if req_path == "/api/files/add":
                entries: list[dict[str, Any]] = []
                for raw_p in body.get("paths", []):
                    p = Path(str(raw_p)).resolve()
                    if p.is_file():
                        entries.append(state.serialize_file_entry(p))
                self._send_json(HTTPStatus.OK, {"files": entries})
                return

            if req_path == "/api/jobs/start":
                files = body.get("files", [])
                options = body.get("options", {})
                if not files:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "请先添加至少一个文件"})
                    return
                started = state.start_job(files, options)
                if not started:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "已有任务正在运行"})
                    return
                self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
                return

            if req_path == "/api/jobs/cancel":
                self._send_json(HTTPStatus.OK, {"cancelled": state.cancel_job()})
                return

            if req_path == "/api/hardware/refresh":
                hw = detect_hardware_fast(force_refresh=True)
                if body.get("apply_recommended", True):
                    cfg = state.config
                    cfg.device = str(hw.recommended["device"])
                    cfg.precision = str(hw.recommended["precision"])
                    cfg.use_tensor_core = bool(hw.recommended["use_tensor_core"])
                    cfg.hardware_initialized = True
                    save_config(cfg)
                self._send_json(HTTPStatus.OK, state.build_bootstrap())
                return

            if req_path == "/api/mirrors/probe":
                custom_p = str(body.get("custom_gh_proxy", state.config.custom_gh_proxy))
                self._send_json(HTTPStatus.OK, {"results": probe_download_mirrors(custom_p)})
                return

            if req_path == "/api/models/download":
                model_id = str(body.get("id", ""))
                ok, msg = state.start_model_download(model_id)
                status = HTTPStatus.ACCEPTED if ok else HTTPStatus.BAD_REQUEST
                self._send_json(status, {"ok": ok, "message": msg})
                return

            if req_path == "/api/tools/download":
                tool_id = str(body.get("id", ""))
                ok, msg = state.start_tool_download(tool_id)
                status = HTTPStatus.ACCEPTED if ok else HTTPStatus.BAD_REQUEST
                self._send_json(status, {"ok": ok, "message": msg})
                return

            if req_path == "/api/setup/download-all":
                ok, msg = state.start_download_all()
                status = HTTPStatus.ACCEPTED if ok else HTTPStatus.BAD_REQUEST
                self._send_json(status, {"ok": ok, "message": msg})
                return

            if req_path == "/api/config":
                cfg = state.config
                for field_name in (
                    "models_dir",
                    "ffmpeg_path",
                    "gifsicle_path",
                    "output_dir",
                    "default_preset",
                    "upscale_model_id",
                    "rife_model_id",
                    "device",
                    "precision",
                    "download_mirror",
                    "custom_gh_proxy",
                ):
                    if field_name in body:
                        setattr(cfg, field_name, str(body[field_name]))
                if "emoji_max_mb" in body:
                    cfg.emoji_max_mb = float(body["emoji_max_mb"])
                for bfield in (
                    "copy_to_desktop",
                    "use_tensor_core",
                    "scene_cut_protect",
                    "preserve_alpha",
                    "use_gifsicle",
                    "setup_prompt_dismissed",
                ):
                    if bfield in body:
                        setattr(cfg, bfield, bool(body[bfield]))
                hw = detect_hardware_fast()
                cfg.device, cfg.precision, cfg.use_tensor_core = validate_execution_settings(
                    hw, cfg.device, cfg.precision, cfg.use_tensor_core
                )
                cfg.hardware_initialized = True
                save_config(cfg)
                self._send_json(HTTPStatus.OK, state.build_bootstrap())
                return

            if req_path == "/api/action/open-folder":
                target = body.get("path")
                if target and Path(target).is_file():
                    subprocess.Popen(["explorer", f"/select,{Path(target).resolve()}"])
                else:
                    folder = Path(target or state.config.output_dir)
                    folder.mkdir(parents=True, exist_ok=True)
                    os.startfile(str(folder))
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if req_path == "/api/action/copy-desktop":
                paths = body.get("paths") or ([body["path"]] if body.get("path") else [])
                desktop = Path.home() / "Desktop"
                copied: list[str] = []
                for raw_p in paths:
                    src = Path(str(raw_p))
                    if src.is_file():
                        dst = desktop / src.name
                        shutil.copy2(src, dst)
                        copied.append(str(dst))
                self._send_json(HTTPStatus.OK, {"copied": copied})
                return

            if req_path == "/api/action/open-external":
                target = body.get("path")
                if not target or not Path(target).exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "文件不存在"})
                    return
                p = Path(target).resolve()
                if p.suffix.lower() == ".webp":
                    webbrowser.open(p.as_uri())
                else:
                    os.startfile(str(p))
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioRequestHandler


class StudioServer:
    """Embedded localhost HTTP + SSE server for EX-Gif Studio."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.state = StudioState(config)
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def start(self) -> str:
        handler = _make_handler(self.state)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._httpd.daemon_threads = True
        port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
