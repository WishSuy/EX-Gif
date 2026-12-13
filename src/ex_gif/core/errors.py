"""Lightweight exception definitions free of heavy ML imports."""


class CancelledError(RuntimeError):
    """Raised when the user cancels an active processing job."""
