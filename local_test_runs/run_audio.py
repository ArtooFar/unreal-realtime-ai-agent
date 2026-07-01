from __future__ import annotations

import asyncio
from datetime import datetime

from common import ROOT_DIR, source_paths
from gemini_local_audio import GeminiLocalAudioTransport

from realtime_unreal import AppConfig
from realtime_unreal.logging_setup import setup_python_log
from realtime_unreal.providers import GeminiLiveSession


async def main() -> None:
    config = AppConfig.from_env(ai_provider="gemini", source_files=source_paths())
    session_dir = (
        ROOT_DIR
        / "historico"
        / f"local_audio_gemini_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    )
    transport = GeminiLocalAudioTransport(
        config.audio,
        history_session_dir=session_dir,
    )
    transport.attach_loop(asyncio.get_running_loop())
    session = GeminiLiveSession(config, transport)
    await session.run()


if __name__ == "__main__":
    setup_python_log(ROOT_DIR / "log_local_audio_gemini.txt")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
