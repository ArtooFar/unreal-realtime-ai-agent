from __future__ import annotations

import asyncio
import contextlib
import signal
from collections.abc import Callable
from pathlib import Path

from .config import AppConfig
from .history import HistoryAudioTransport, TranscriptHistoryWriter
from .providers import GeminiLiveSession
from .transports.base import AudioTransport
from .transports.local_audio import LocalAudioTransport
from .transports.websocket_bridge import WebSocketBridgeTransport


ProviderFactory = Callable[[AppConfig, AudioTransport], object]

PROVIDERS: dict[str, ProviderFactory] = {
    "gemini": GeminiLiveSession,
}


class RealtimeUnrealApp:
    def __init__(self, config: AppConfig):
        self.config = config
        history_root = Path(__file__).resolve().parents[1] / "historico"
        self.history = TranscriptHistoryWriter(history_root)
        self.transport = HistoryAudioTransport(
            self._build_transport(config, self.history.session_dir),
            self.history,
        )
        self.session = self._build_session(config, self.transport)

    def _build_transport(self, config: AppConfig, history_session_dir: Path) -> AudioTransport:
        if config.transport_mode == "local":
            return LocalAudioTransport(config.audio)
        if config.transport_mode == "websocket":
            return WebSocketBridgeTransport(
                config.audio,
                config.bridge,
                history_session_dir=history_session_dir,
            )
        raise ValueError(
            f"TRANSPORT_MODE invalido: {config.transport_mode}. Use 'local' ou 'websocket'."
        )

    def _build_session(self, config: AppConfig, transport: AudioTransport):
        provider = PROVIDERS.get(config.ai_provider)
        if provider is not None:
            return provider(config, transport)
        raise ValueError(
            f"AI_PROVIDER invalido: {config.ai_provider}. Use 'gemini'."
        )

    async def run(self) -> None:
        if hasattr(self.transport, "attach_loop"):
            self.transport.attach_loop(asyncio.get_running_loop())

        loop = asyncio.get_running_loop()

        def _request_shutdown() -> None:
            asyncio.create_task(self.shutdown())

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                with contextlib.suppress(NotImplementedError):
                    loop.add_signal_handler(sig, _request_shutdown)

        try:
            await self.session.run()
        finally:
            await self.shutdown()

    async def shutdown(self) -> None:
        await self.session.shutdown()
