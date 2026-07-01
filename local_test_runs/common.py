from __future__ import annotations

import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_FOLDER = "fontes"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def source_paths() -> list[str]:
    folder = ROOT_DIR / SOURCE_FOLDER
    if folder.exists():
        return [str(folder)]
    return []
