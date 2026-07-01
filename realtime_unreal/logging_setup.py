from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO


class _TeeStream:
    def __init__(self, console: TextIO, log_file: TextIO):
        self._console = console
        self._log_file = log_file

    def write(self, text: str) -> int:
        self._console.write(text)
        self._log_file.write(text)
        self._log_file.flush()
        return len(text)

    def flush(self) -> None:
        self._console.flush()
        self._log_file.flush()

    @property
    def encoding(self) -> str:
        return getattr(self._console, "encoding", None) or "utf-8"


def setup_python_log(log_path: str | Path) -> Path:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    log_file = path.open("w", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.__stdout__, log_file)  # type: ignore[assignment]
    sys.stderr = _TeeStream(sys.__stderr__, log_file)  # type: ignore[assignment]
    print(f"Log Python em {path}")
    print(f"Inicio da sessao: {datetime.now().isoformat(timespec='seconds')}")
    return path
