from __future__ import annotations

import asyncio
import contextlib
import ctypes
from pathlib import Path
from typing import Optional

import pyaudio

from realtime_unreal.config import AudioConfig
from realtime_unreal.transports.base import AudioInputEvent, AudioTransport


SPACE_KEY = 0x20


class GeminiLocalAudioTransport(AudioTransport):
    def __init__(self, config: AudioConfig, *, history_session_dir: Path):
        self.config = config
        self.history_session_dir = history_session_dir
        self.history_session_dir.mkdir(parents=True, exist_ok=True)
        self._audio = pyaudio.PyAudio()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._input_queue: asyncio.Queue[AudioInputEvent] = asyncio.Queue(maxsize=100)
        self._mic_stream = None
        self._speaker_stream = None
        self._closed = False
        self._push_to_talk_task: asyncio.Task | None = None
        self._talking = False

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _open_streams(self) -> None:
        self._mic_stream = self._audio.open(
            format=pyaudio.paInt16,
            channels=self.config.realtime_channels,
            rate=self.config.realtime_rate,
            input=True,
            frames_per_buffer=self.config.local_chunk_size,
            stream_callback=self._on_mic_data,
        )
        self._speaker_stream = self._audio.open(
            format=pyaudio.paInt16,
            channels=self.config.realtime_channels,
            rate=self.config.realtime_rate,
            output=True,
        )

    def _on_mic_data(self, in_data, frame_count, time_info, status_flags):
        if self._closed:
            return (None, pyaudio.paComplete)
        if not self._talking:
            return (None, pyaudio.paContinue)
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._queue_audio, in_data)
        return (None, pyaudio.paContinue)

    def _queue_event(self, event: AudioInputEvent) -> None:
        try:
            self._input_queue.put_nowait(event)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                _ = self._input_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._input_queue.put_nowait(event)

    def _queue_audio(self, pcm16: bytes) -> None:
        if self._closed or not self._talking or not pcm16:
            return
        self._queue_event(AudioInputEvent("audio", pcm16))

    async def _watch_push_to_talk(self) -> None:
        while not self._closed:
            space_down = bool(ctypes.windll.user32.GetAsyncKeyState(SPACE_KEY) & 0x8000)
            if space_down and not self._talking:
                self._queue_event(AudioInputEvent("start"))
                self._talking = True
                await self.publish_event("status", {"message": "Gravando. Solte SPACE para enviar."})
            elif not space_down and self._talking:
                self._talking = False
                self._queue_event(AudioInputEvent("commit"))
                await self.publish_event("status", {"message": "Audio enviado."})
            await asyncio.sleep(0.025)

    async def start(self) -> None:
        if self._loop is None:
            self.attach_loop(asyncio.get_running_loop())
        if self._mic_stream is None or self._speaker_stream is None:
            self._open_streams()
        self._mic_stream.start_stream()
        if self._push_to_talk_task is None or self._push_to_talk_task.done():
            self._push_to_talk_task = asyncio.create_task(self._watch_push_to_talk())
        await self.publish_event(
            "status",
            {"message": "Microfone local Gemini iniciado. Segure SPACE para falar."},
        )

    async def stop(self) -> None:
        self._closed = True
        if self._push_to_talk_task is not None:
            self._push_to_talk_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._push_to_talk_task
            self._push_to_talk_task = None
        for stream_name in ("_mic_stream", "_speaker_stream"):
            stream = getattr(self, stream_name)
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop_stream()
                    stream.close()
                setattr(self, stream_name, None)
        with contextlib.suppress(Exception):
            self._audio.terminate()
        with contextlib.suppress(asyncio.QueueFull):
            self._input_queue.put_nowait(AudioInputEvent("clear"))

    async def read_input_event(self) -> AudioInputEvent:
        return await self._input_queue.get()

    async def begin_output_audio(self) -> None:
        pass

    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        if self._speaker_stream is not None:
            await asyncio.to_thread(self._speaker_stream.write, pcm_bytes)

    async def end_output_audio(self) -> None:
        pass

    async def publish_event(self, event_type: str, payload: dict) -> None:
        if event_type == "input_transcript":
            print(f"\n[voce] {payload.get('text', '')}")
        elif event_type == "output_transcript":
            print(f"\n[assistente] {payload.get('text', '')}")
        elif event_type == "status":
            print(f"[status] {payload.get('message', '')}")
        elif event_type == "error":
            print(f"[erro] {payload.get('message', '')}")
        elif event_type == "tool_call":
            print(f"[tool] {payload.get('name')} {payload.get('arguments', '')}")
        else:
            print(f"[evento:{event_type}] {payload}")
