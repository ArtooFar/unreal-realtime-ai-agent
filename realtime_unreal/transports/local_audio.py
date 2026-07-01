from __future__ import annotations

import asyncio
import contextlib
from typing import Optional

import pyaudio

from ..config import AudioConfig
from .base import AudioInputEvent, AudioTransport


class LocalAudioTransport(AudioTransport):
    def __init__(self, config: AudioConfig):
        self.config = config
        self._audio = pyaudio.PyAudio()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._input_queue: asyncio.Queue[AudioInputEvent] = asyncio.Queue(maxsize=100)
        self._mic_stream = None
        self._speaker_stream = None
        self._closed = False

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _on_mic_data(self, in_data, frame_count, time_info, status_flags):
        if self._closed:
            return (None, pyaudio.paComplete)
        if self._loop is not None:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._push_audio, in_data)
        return (None, pyaudio.paContinue)

    def _push_audio(self, chunk: bytes) -> None:
        if self._closed:
            return
        event = AudioInputEvent("audio", chunk)
        try:
            self._input_queue.put_nowait(event)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                _ = self._input_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._input_queue.put_nowait(event)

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

    async def start(self) -> None:
        if self._loop is None:
            self.attach_loop(asyncio.get_running_loop())
        if self._mic_stream is None or self._speaker_stream is None:
            self._open_streams()
        self._mic_stream.start_stream()
        await self.publish_event("status", {"message": "Microfone local iniciado."})

    async def stop(self) -> None:
        self._closed = True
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
        else:
            print(f"[evento:{event_type}] {payload}")
