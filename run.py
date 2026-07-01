import asyncio
from pathlib import Path

from realtime_unreal import AppConfig, RealtimeUnrealApp
from realtime_unreal.logging_setup import setup_python_log

# Pasta lida automaticamente como fontes de contexto.
# Jogue arquivos .txt, .md, .json, .csv, .docx ou .pdf aqui dentro.
SOURCE_FOLDER = "fontes"


def source_paths() -> list[str]:
    folder = Path(__file__).resolve().parent / SOURCE_FOLDER
    if folder.exists():
        return [str(folder)]
    return []


async def main() -> None:
    config = AppConfig.from_env(
        source_files=source_paths(),
    )
    app = RealtimeUnrealApp(config)
    await app.run()


if __name__ == "__main__":
    setup_python_log(Path(__file__).resolve().parent / "log.txt")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
