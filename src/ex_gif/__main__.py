from __future__ import annotations

import ctypes
import sys
import traceback
from pathlib import Path


def _show_startup_error(msg: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, msg, "EX-Gif Studio 启动失败", 0x10)
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--cli" in args or "--input" in args or "-h" in args or "--help" in args:
        from ex_gif.cli import run_cli

        return run_cli(args)

    try:
        from ex_gif.ui.studio_window import launch_studio_gui

        return launch_studio_gui()
    except Exception:
        tb = traceback.format_exc()
        log_dir = Path(__file__).resolve().parent.parent.parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "startup.log"
        log_file.write_text(tb, encoding="utf-8")
        _show_startup_error(f"启动 EX-Gif Studio 时发生错误，详情已写入:\n{log_file}\n\n{tb[-600:]}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
