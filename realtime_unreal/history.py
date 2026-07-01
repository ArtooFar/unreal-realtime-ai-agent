from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from .transports.base import AudioInputEvent, AudioTransport


Speaker = Literal["user", "agent"]
GMT_MINUS_3 = timezone(timedelta(hours=-3), "GMT-3")


class TranscriptHistoryWriter:
    def __init__(self, root_dir: Path):
        self.started_at = datetime.now(GMT_MINUS_3)
        self.session_dir = self._create_session_dir(root_dir, self.started_at)
        self._user_file = (self.session_dir / "user.jsonl").open("a", encoding="utf-8")
        self._agent_file = (self.session_dir / "agent.jsonl").open("a", encoding="utf-8")
        self._combined_file = (self.session_dir / "user+agent.jsonl").open(
            "a",
            encoding="utf-8",
        )

    def write(self, speaker: Speaker, text: str) -> None:
        text = str(text).strip()
        if not text:
            return

        record = {
            "timestamp": datetime.now(GMT_MINUS_3).isoformat(timespec="milliseconds"),
            "speaker": speaker,
            "text": text,
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"

        if speaker == "user":
            self._user_file.write(line)
            self._user_file.flush()
        else:
            self._agent_file.write(line)
            self._agent_file.flush()

        self._combined_file.write(line)
        self._combined_file.flush()

    def close(self) -> None:
        for file in (self._user_file, self._agent_file, self._combined_file):
            file.close()

    @staticmethod
    def _create_session_dir(root_dir: Path, started_at: datetime) -> Path:
        root_dir.mkdir(parents=True, exist_ok=True)
        base_name = started_at.strftime("%Y-%m-%d_%H-%M")
        session_dir = root_dir / base_name
        if not session_dir.exists():
            session_dir.mkdir()
            return session_dir

        for index in range(2, 100):
            candidate = root_dir / f"{base_name}_{index:02d}"
            if not candidate.exists():
                candidate.mkdir()
                return candidate

        raise RuntimeError(f"Nao foi possivel criar pasta de historico para {base_name}")


class HistoryAudioTransport(AudioTransport):
    def __init__(self, wrapped: AudioTransport, history: TranscriptHistoryWriter):
        self._wrapped = wrapped
        self._history = history

    def attach_loop(self, loop) -> None:
        attach_loop = getattr(self._wrapped, "attach_loop", None)
        if attach_loop is not None:
            attach_loop(loop)

    @property
    def history_session_dir(self) -> Path:
        return self._history.session_dir

    async def start(self) -> None:
        await self._wrapped.start()
        await self.publish_event(
            "status",
            {"message": f"Historico JSONL em {self._history.session_dir}"},
        )

    async def stop(self) -> None:
        try:
            await self._wrapped.stop()
        finally:
            self._history.close()

    async def read_input_event(self) -> AudioInputEvent:
        return await self._wrapped.read_input_event()

    async def begin_output_audio(self) -> None:
        await self._wrapped.begin_output_audio()

    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        await self._wrapped.write_output_audio(pcm_bytes)

    async def end_output_audio(self) -> None:
        await self._wrapped.end_output_audio()

    async def publish_event(self, event_type: str, payload: dict) -> None:
        if event_type == "input_transcript":
            self._maybe_write("user", payload)
        elif event_type == "output_transcript":
            self._maybe_write("agent", payload)

        await self._wrapped.publish_event(event_type, payload)

    def _maybe_write(self, speaker: Speaker, payload: dict) -> None:
        if payload.get("partial", False):
            return

        text = str(payload.get("text", "")).strip()
        if not text:
            return

        self._history.write(speaker, text)
