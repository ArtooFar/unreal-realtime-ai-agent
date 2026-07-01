from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import socket
import struct
import time
from collections import deque
from pathlib import Path
from typing import Optional

from websockets.asyncio.server import ServerConnection, serve

from ..audio_conversion import StatefulPcm16Converter
from ..config import AudioConfig, WebSocketBridgeConfig
from ..recording import AudioSessionRecorder
from .base import AudioInputEvent, AudioTransport


class DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, bridge_config: WebSocketBridgeConfig):
        self.bridge_config = bridge_config
        self.transport = None

    def connection_made(self, transport) -> None:
        self.transport = transport
        sock = transport.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        print(
            f"Discovery UDP em {self.bridge_config.discovery_host}:"
            f"{self.bridge_config.discovery_port}"
        )

    def datagram_received(self, data: bytes, addr) -> None:
        if data.strip() != self.bridge_config.discovery_request:
            return
        print(f"Discovery request de {addr[0]}:{addr[1]}")
        targets = [addr]
        if addr[0] not in ("127.0.0.1", "localhost"):
            targets.append(("127.0.0.1", addr[1]))
            targets.append(("255.255.255.255", addr[1]))

        sent_targets = set()
        for target in targets:
            if target in sent_targets:
                continue
            sent_targets.add(target)
            try:
                self.transport.sendto(self.bridge_config.discovery_response, target)
                print(f"Discovery response para {target[0]}:{target[1]}")
            except OSError as exc:
                print(f"Falha ao responder discovery para {target[0]}:{target[1]}: {exc}")


class WebSocketBridgeTransport(AudioTransport):
    """Servidor WebSocket compativel com o teste da Unreal.

    Entrada da Unreal:
      - texto "start" ou JSON {"type":"start", ...metadata}
      - chunks binarios float32/pcm16
      - texto "stop" ou JSON {"type":"stop"}

    Saida para Unreal:
      - JSON {"type":"assistant_audio_start", "sample_rate":24000, ...}
      - chunks binarios PCM16 mono 24 kHz
      - JSON {"type":"assistant_audio_end"}
      - eventos JSON de status/transcript/tool.
    """

    def __init__(
        self,
        audio_config: AudioConfig,
        bridge_config: WebSocketBridgeConfig,
        *,
        history_session_dir: Path | None = None,
    ):
        self.audio_config = audio_config
        self.bridge_config = bridge_config
        self._input_queue: asyncio.Queue[AudioInputEvent] = asyncio.Queue(maxsize=200)
        self._converter = StatefulPcm16Converter(audio_config.realtime_rate)
        self._server = None
        self._discovery_transport = None
        self._client: Optional[ServerConnection] = None
        self._clients: set[ServerConnection] = set()
        self._client_connected = asyncio.Event()
        self._stopped = False
        self._is_recording = False
        self._input_chunk_count = 0
        self._input_byte_count = 0
        self._output_chunk_count = 0
        self._output_byte_count = 0
        self._assistant_output_active = False
        self._assistant_output_started_at = 0.0
        self._assistant_output_last_audio_at = 0.0
        self._vad_active = False
        self._vad_candidate_active = False
        self._vad_ignore_until = 0.0
        self._vad_last_voice_time = 0.0
        self._vad_silence_bytes = 0
        self._vad_pending_voice_bytes = 0
        self._vad_start_byte_limit = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.vad_start_ms / 1000),
        )
        self._vad_min_speech_byte_limit = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.vad_min_speech_ms / 1000),
        )
        self._vad_silence_byte_limit = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.vad_silence_ms / 1000),
        )
        self._vad_noise_floor = 0.0
        self._vad_preroll: deque[bytes] = deque()
        self._vad_preroll_bytes = 0
        self._vad_candidate: deque[bytes] = deque()
        self._vad_candidate_bytes = 0
        self._vad_candidate_voice_bytes = 0
        self._vad_candidate_silence_bytes = 0
        self._vad_max_preroll_bytes = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.vad_preroll_ms / 1000),
        )
        self._vad_silence_seconds = max(0.2, audio_config.vad_silence_ms / 1000)
        self._assistant_buffer_preroll: deque[bytes] = deque()
        self._assistant_buffer_preroll_bytes = 0
        self._assistant_buffer_max_preroll_bytes = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.assistant_input_preroll_ms / 1000),
        )
        self._assistant_buffer: deque[bytes] = deque()
        self._assistant_buffer_bytes = 0
        self._assistant_buffer_max_bytes = max(
            2,
            int(audio_config.realtime_rate * 2 * audio_config.assistant_input_buffer_audio_ms / 1000),
        )
        self._assistant_buffer_active = False
        self._assistant_buffer_silence_bytes = 0
        self._assistant_buffer_expires_at = 0.0
        self._context_history_file = None
        if history_session_dir is not None:
            self._context_history_file = (history_session_dir / "agent_context.jsonl").open(
                "a",
                encoding="utf-8",
            )
        self._input_sample_rate = audio_config.unreal_sample_rate
        self._input_channels = audio_config.unreal_channels
        self._input_format = audio_config.unreal_format
        recordings_root = Path(bridge_config.recordings_dir)
        if not recordings_root.is_absolute():
            recordings_root = Path(__file__).resolve().parents[2] / recordings_root
        self._recorder = AudioSessionRecorder(
            recordings_root,
            session_dir=history_session_dir,
            input_sample_rate=audio_config.realtime_rate,
            input_channels=1,
            output_sample_rate=audio_config.realtime_rate,
            output_channels=audio_config.realtime_channels,
            enabled=bridge_config.record_audio,
        )

    async def _queue_event(self, event: AudioInputEvent) -> None:
        try:
            self._input_queue.put_nowait(event)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                _ = self._input_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._input_queue.put_nowait(event)

    async def _send_json(self, payload: dict) -> None:
        await self._send_to_clients(json.dumps(payload))

    async def _send_json_to_active_client(self, payload: dict) -> None:
        await self._send_to_active_client(json.dumps(payload))

    async def _send_to_clients(self, message: str | bytes) -> None:
        stale_clients: list[ServerConnection] = []
        for client in list(self._clients):
            try:
                await client.send(message)
            except Exception:
                stale_clients.append(client)

        for client in stale_clients:
            self._clients.discard(client)

        if self._client not in self._clients:
            self._client = next(iter(self._clients), None)
        if self._clients:
            self._client_connected.set()
        else:
            self._client_connected.clear()

    async def _send_to_active_client(self, message: str | bytes) -> None:
        client = self._client or next(iter(self._clients), None)
        if client is None:
            return

        try:
            await client.send(message)
            return
        except Exception:
            self._clients.discard(client)

        self._client = next(iter(self._clients), None)
        if self._clients:
            self._client_connected.set()
        else:
            self._client_connected.clear()

    def _pcm16_stats(self, pcm16: bytes) -> tuple[float, int]:
        sample_count = len(pcm16) // 2
        if sample_count <= 0:
            return 0.0, 0
        samples = struct.unpack("<" + "h" * sample_count, pcm16[: sample_count * 2])
        peak = max(abs(sample) for sample in samples)
        rms = (sum(sample * sample for sample in samples) / sample_count) ** 0.5
        return rms, peak

    def _is_voice_chunk(
        self,
        pcm16: bytes,
        *,
        rms_threshold: int | None = None,
        peak_threshold: int | None = None,
        update_noise_floor: bool = True,
    ) -> bool:
        rms, peak = self._pcm16_stats(pcm16)
        rms_limit = float(rms_threshold or self.audio_config.vad_rms_threshold)
        peak_limit = float(peak_threshold or self.audio_config.vad_peak_threshold)
        if update_noise_floor:
            rms_limit = max(rms_limit, self._vad_noise_floor * 4.0)
            peak_limit = max(peak_limit, self._vad_noise_floor * 12.0)
        is_voice = rms >= rms_limit or (
            peak >= peak_limit and rms >= float(self.audio_config.vad_peak_min_rms)
        )
        if update_noise_floor and not self._vad_active and not is_voice:
            if self._vad_noise_floor <= 0.0:
                self._vad_noise_floor = rms
            else:
                self._vad_noise_floor = min(
                    max(self._vad_noise_floor * 0.98 + rms * 0.02, 1.0),
                    float(self.audio_config.vad_rms_threshold),
                )
        return is_voice

    def _append_limited_audio(
        self,
        buffer: deque[bytes],
        byte_count: int,
        max_bytes: int,
        pcm16: bytes,
    ) -> int:
        if not pcm16:
            return byte_count
        buffer.append(pcm16)
        byte_count += len(pcm16)
        while byte_count > max_bytes and buffer:
            removed = buffer.popleft()
            byte_count -= len(removed)
        return byte_count

    def _append_preroll(self, pcm16: bytes) -> None:
        self._vad_preroll_bytes = self._append_limited_audio(
            self._vad_preroll,
            self._vad_preroll_bytes,
            self._vad_max_preroll_bytes,
            pcm16,
        )

    def _append_vad_candidate(self, pcm16: bytes) -> None:
        if not pcm16:
            return
        self._vad_candidate.append(pcm16)
        self._vad_candidate_bytes += len(pcm16)

    def _clear_vad_candidate(self) -> None:
        self._vad_candidate.clear()
        self._vad_candidate_bytes = 0
        self._vad_candidate_voice_bytes = 0
        self._vad_candidate_silence_bytes = 0
        self._vad_candidate_active = False
        self._vad_pending_voice_bytes = 0

    def _append_assistant_preroll(self, pcm16: bytes) -> None:
        self._assistant_buffer_preroll_bytes = self._append_limited_audio(
            self._assistant_buffer_preroll,
            self._assistant_buffer_preroll_bytes,
            self._assistant_buffer_max_preroll_bytes,
            pcm16,
        )

    def _append_assistant_buffer(self, pcm16: bytes) -> None:
        self._assistant_buffer_bytes = self._append_limited_audio(
            self._assistant_buffer,
            self._assistant_buffer_bytes,
            self._assistant_buffer_max_bytes,
            pcm16,
        )

    def _clear_assistant_buffer(self) -> None:
        self._assistant_buffer_preroll.clear()
        self._assistant_buffer_preroll_bytes = 0
        self._assistant_buffer.clear()
        self._assistant_buffer_bytes = 0
        self._assistant_buffer_active = False
        self._assistant_buffer_silence_bytes = 0
        self._assistant_buffer_expires_at = 0.0

    def _expire_assistant_buffer_if_needed(self) -> None:
        if self._assistant_buffer_bytes and time.monotonic() > self._assistant_buffer_expires_at:
            print("Audio guardado durante fala da IA expirou; descartando.")
            self._clear_assistant_buffer()

    async def _send_input_audio(self, pcm16: bytes) -> None:
        self._input_chunk_count += 1
        self._input_byte_count += len(pcm16)
        if self._input_chunk_count == 1 or self._input_chunk_count % 250 == 0:
            print(
                "Audio enviado para IA: "
                f"chunks={self._input_chunk_count} bytes={self._input_byte_count}"
            )
        self._recorder.write_input(pcm16)
        await self._queue_event(AudioInputEvent("audio", pcm16))

    async def _begin_vad_turn(self) -> None:
        self._vad_active = True
        self._vad_candidate_active = False
        self._vad_last_voice_time = time.monotonic()
        self._vad_silence_bytes = 0
        self._vad_pending_voice_bytes = 0
        self._input_chunk_count = 0
        self._input_byte_count = 0
        self._recorder.start_input_segment()
        await self._queue_event(AudioInputEvent("start"))
        await self.publish_event(
            "input_audio_start",
            {
                "sample_rate": self._input_sample_rate,
                "channels": self._input_channels,
                "format": self._input_format,
                "vad": True,
            },
        )
        print(
            "VAD iniciou fala "
            f"(buffer={self._vad_candidate_bytes or self._vad_preroll_bytes} bytes, "
            f"voice={self._vad_candidate_voice_bytes} bytes, "
            f"rms_threshold={self.audio_config.vad_rms_threshold}, "
            f"peak_threshold={self.audio_config.vad_peak_threshold})"
        )
        self._expire_assistant_buffer_if_needed()
        if self._assistant_buffer:
            print(
                "Enviando audio guardado durante fala da IA junto com a nova fala: "
                f"bytes={self._assistant_buffer_bytes}"
            )
            while self._assistant_buffer:
                await self._send_input_audio(self._assistant_buffer.popleft())
            self._clear_assistant_buffer()
        while self._vad_candidate:
            await self._send_input_audio(self._vad_candidate.popleft())
        self._clear_vad_candidate()
        while self._vad_preroll:
            await self._send_input_audio(self._vad_preroll.popleft())
        self._vad_preroll_bytes = 0

    async def _begin_vad_candidate(self) -> None:
        self._vad_candidate_active = True
        self._vad_candidate_voice_bytes = self._vad_pending_voice_bytes
        self._vad_candidate_silence_bytes = 0
        while self._vad_preroll:
            self._append_vad_candidate(self._vad_preroll.popleft())
        self._vad_preroll_bytes = 0
        print(
            "VAD candidato detectado "
            f"(voice={self._vad_candidate_voice_bytes} bytes, "
            f"min_voice={self._vad_min_speech_byte_limit} bytes)"
        )

    async def _commit_vad_turn(self, reason: str) -> None:
        if not self._vad_active:
            return
        self._vad_active = False
        self._vad_ignore_until = time.monotonic() + self.audio_config.vad_cooldown_ms / 1000
        self._recorder.end_input_segment()
        await self._queue_event(AudioInputEvent("commit"))
        await self.publish_event("input_audio_stop", {"reason": reason, "vad": True})
        print(f"VAD finalizou fala: {reason}")

    async def _handle_vad_candidate_audio(self, pcm16: bytes, is_voice: bool) -> None:
        self._append_vad_candidate(pcm16)
        if is_voice:
            self._vad_candidate_voice_bytes += len(pcm16)
            self._vad_candidate_silence_bytes = 0
        else:
            self._vad_candidate_silence_bytes += len(pcm16)

        if self._vad_candidate_voice_bytes >= self._vad_min_speech_byte_limit:
            await self._begin_vad_turn()
            return

        if self._vad_candidate_silence_bytes >= self._vad_silence_byte_limit:
            print(
                "VAD descartou ruido curto "
                f"(voice={self._vad_candidate_voice_bytes} bytes, "
                f"min_voice={self._vad_min_speech_byte_limit} bytes)"
            )
            self._clear_vad_candidate()

    async def _handle_audio_while_assistant_speaks(self, pcm16: bytes) -> None:
        if not self.audio_config.assistant_input_buffer_enabled:
            return

        is_voice = self._is_voice_chunk(
            pcm16,
            rms_threshold=self.audio_config.assistant_input_rms_threshold,
            peak_threshold=self.audio_config.assistant_input_peak_threshold,
            update_noise_floor=False,
        )

        if not self._assistant_buffer_active:
            self._append_assistant_preroll(pcm16)
            if not is_voice:
                return
            self._assistant_buffer_active = True
            self._assistant_buffer_silence_bytes = 0
            while self._assistant_buffer_preroll:
                self._append_assistant_buffer(self._assistant_buffer_preroll.popleft())
            self._assistant_buffer_preroll_bytes = 0
            print(
                "Detectei fala durante resposta da IA; guardando sem interromper "
                f"(rms_threshold={self.audio_config.assistant_input_rms_threshold}, "
                f"peak_threshold={self.audio_config.assistant_input_peak_threshold})."
            )
            return

        self._append_assistant_buffer(pcm16)
        if is_voice:
            self._assistant_buffer_silence_bytes = 0
        else:
            self._assistant_buffer_silence_bytes += len(pcm16)
            if self._assistant_buffer_silence_bytes >= self._vad_silence_byte_limit:
                self._assistant_buffer_active = False

    async def _handle_binary_audio(self, message: bytes) -> None:
        if not self._is_recording:
            return
        try:
            pcm16 = self._converter.convert(
                message,
                sample_rate=self._input_sample_rate,
                channels=self._input_channels,
                audio_format=self._input_format,
            )
        except ValueError as exc:
            await self.publish_event("error", {"message": str(exc)})
            self._is_recording = False
            return

        if not pcm16:
            return

        if self._assistant_output_active and self._assistant_output_is_stale():
            stale_seconds = (
                time.monotonic()
                - (self._assistant_output_last_audio_at or self._assistant_output_started_at)
            )
            await self.publish_event(
                "status",
                {
                    "message": (
                        "Resposta da IA parecia presa como ativa; "
                        f"liberando microfone apos {stale_seconds:.1f}s sem audio."
                    )
                },
            )
            await self.end_output_audio()

        if self._assistant_output_active:
            await self._handle_audio_while_assistant_speaks(pcm16)
            return

        self._expire_assistant_buffer_if_needed()
        if time.monotonic() < self._vad_ignore_until:
            return
        now = time.monotonic()
        is_voice = self._is_voice_chunk(pcm16)

        if not self._vad_active:
            if self._vad_candidate_active:
                await self._handle_vad_candidate_audio(pcm16, is_voice)
                return

            self._append_preroll(pcm16)
            if is_voice:
                self._vad_pending_voice_bytes += len(pcm16)
            else:
                self._vad_pending_voice_bytes = 0
            if self._vad_pending_voice_bytes >= self._vad_start_byte_limit:
                await self._begin_vad_candidate()
            return

        await self._send_input_audio(pcm16)
        if is_voice:
            self._vad_last_voice_time = now
            self._vad_silence_bytes = 0
        else:
            self._vad_silence_bytes += len(pcm16)

        if self._vad_silence_bytes >= self._vad_silence_byte_limit:
            await self._commit_vad_turn(f"silencio {self._vad_silence_seconds:.2f}s")

    async def _handle_text_message(self, raw_message: str) -> None:
        if len(raw_message) > 500 or "\"type\":\"agent_context_update\"" in raw_message:
            print(f"Mensagem texto da Unreal: <{len(raw_message)} chars>")
        else:
            print(f"Mensagem texto da Unreal: {raw_message}")
        if raw_message == "start":
            await self._start_input({})
            return
        if raw_message == "stop":
            await self._stop_input()
            return

        try:
            message = json.loads(raw_message)
        except json.JSONDecodeError:
            await self.publish_event("status", {"message": f"Mensagem ignorada: {raw_message}"})
            return

        message_type = message.get("type")
        if message_type == "start":
            await self._start_input(message)
        elif message_type == "stop":
            await self._stop_input()
        elif message_type == "agent_context_update":
            await self._handle_agent_context_update(message)
        elif message_type == "assistant_audio_playback_finished":
            await self._queue_event(AudioInputEvent("assistant_audio_finished"))
        elif message_type == "input_audio":
            b64_data = message.get("data", "")
            if b64_data:
                await self._handle_binary_audio(base64.b64decode(b64_data))
        elif message_type == "ping":
            await self._send_json({"type": "pong"})
        else:
            await self.publish_event("status", {"message": f"Mensagem ignorada: {message_type}"})

    async def _handle_agent_context_update(self, message: dict) -> None:
        if self._context_history_file is not None:
            self._context_history_file.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._context_history_file.flush()

        focus_event = message.get("focus_event")
        focus_text = ""
        if isinstance(focus_event, dict):
            focus_text = (
                f" focus={focus_event.get('domain', '')}."
                f"{focus_event.get('type', '')}"
                f" critical={focus_event.get('critical', False)}"
            )
        print(
            "Contexto Unreal recebido: "
            f"trigger={message.get('trigger', '')} "
            f"seq={message.get('context_sequence', '')}"
            f"{focus_text}"
        )
        await self._queue_event(AudioInputEvent("agent_context", payload=message))

    async def _start_input(self, metadata: dict) -> None:
        self._input_sample_rate = int(metadata.get("sample_rate", self.audio_config.unreal_sample_rate))
        self._input_channels = int(metadata.get("channels", self.audio_config.unreal_channels))
        self._input_format = str(metadata.get("format", self.audio_config.unreal_format))
        self._input_chunk_count = 0
        self._input_byte_count = 0
        self._vad_active = False
        self._clear_vad_candidate()
        self._vad_last_voice_time = 0.0
        self._vad_silence_bytes = 0
        self._vad_pending_voice_bytes = 0
        self._vad_preroll.clear()
        self._vad_preroll_bytes = 0
        self._converter.reset()
        self._is_recording = True
        await self.publish_event("status", {"message": "Mic stream ativo; aguardando voz pelo VAD."})

    async def _stop_input(self) -> None:
        if not self._is_recording:
            return
        if self._vad_active:
            await self._commit_vad_turn("fim da captura")
        self._is_recording = False
        self._vad_preroll.clear()
        self._vad_preroll_bytes = 0
        self._vad_pending_voice_bytes = 0
        self._clear_vad_candidate()
        self._clear_assistant_buffer()
        await self.publish_event("status", {"message": "Mic stream encerrado."})

    async def _handle_client(self, websocket: ServerConnection) -> None:
        self._clients.add(websocket)
        self._client = websocket
        self._client_connected.set()
        print(f"Cliente WebSocket conectado: {websocket.remote_address} total={len(self._clients)}")
        await websocket.send(json.dumps(
            {
                "type": "status",
                "message": "Cliente conectado a ponte WebSocket.",
                "input_default_sample_rate": self.audio_config.unreal_sample_rate,
                "input_default_channels": self.audio_config.unreal_channels,
                "input_default_format": self.audio_config.unreal_format,
                "output_sample_rate": self.audio_config.realtime_rate,
                "output_channels": self.audio_config.realtime_channels,
                "output_format": "pcm16",
            }
        ))

        try:
            async for message in websocket:
                self._client = websocket
                if isinstance(message, bytes):
                    await self._handle_binary_audio(message)
                else:
                    await self._handle_text_message(message)
        finally:
            self._clients.discard(websocket)
            print(f"Cliente WebSocket desconectado: {websocket.remote_address} total={len(self._clients)}")
            if self._client is websocket:
                self._client = next(iter(self._clients), None)
            if not self._clients:
                self._client_connected.clear()
                self._is_recording = False

    async def start(self) -> None:
        self._recorder.start()
        loop = asyncio.get_running_loop()
        self._discovery_transport, _ = await loop.create_datagram_endpoint(
            lambda: DiscoveryProtocol(self.bridge_config),
            local_addr=(self.bridge_config.discovery_host, self.bridge_config.discovery_port),
            allow_broadcast=True,
        )
        self._server = await serve(
            self._handle_client,
            self.bridge_config.host,
            self.bridge_config.port,
            max_size=None,
        )
        await self.publish_event(
            "status",
            {"message": f"Ponte WebSocket ouvindo em ws://{self.bridge_config.host}:{self.bridge_config.port}"},
        )
        if self.bridge_config.record_audio and self._recorder.audio_dir is not None:
            await self.publish_event(
                "status",
                {"message": f"Gravando WAVs em {self._recorder.audio_dir}"},
            )

    async def stop(self) -> None:
        self._stopped = True
        self._recorder.close()
        if self._context_history_file is not None:
            self._context_history_file.close()
            self._context_history_file = None
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._discovery_transport is not None:
            self._discovery_transport.close()
            self._discovery_transport = None
        with contextlib.suppress(asyncio.QueueFull):
            self._input_queue.put_nowait(AudioInputEvent("clear"))

    async def read_input_event(self) -> AudioInputEvent:
        while not self._stopped:
            if self._client is None:
                await self._client_connected.wait()
            return await self._input_queue.get()
        return AudioInputEvent("clear")

    async def begin_output_audio(self) -> None:
        if self._assistant_buffer_bytes:
            print("Descartando audio guardado antigo antes de nova resposta da IA.")
            self._clear_assistant_buffer()
        self._output_chunk_count = 0
        self._output_byte_count = 0
        self._assistant_output_active = True
        now = time.monotonic()
        self._assistant_output_started_at = now
        self._assistant_output_last_audio_at = now
        self._assistant_buffer_preroll.clear()
        self._assistant_buffer_preroll_bytes = 0
        self._assistant_buffer_active = False
        self._assistant_buffer_silence_bytes = 0
        print(f"Audio de resposta iniciado para cliente ativo: {self._client.remote_address if self._client else None}")
        self._recorder.start_output_segment()
        await self._send_json_to_active_client(
            {
                "type": "assistant_audio_start",
                "sample_rate": self.audio_config.realtime_rate,
                "channels": self.audio_config.realtime_channels,
                "format": "pcm16",
            }
        )

    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        self._assistant_output_last_audio_at = time.monotonic()
        self._recorder.write_output(pcm_bytes)
        self._output_chunk_count += 1
        self._output_byte_count += len(pcm_bytes)
        if self._output_chunk_count == 1 or self._output_chunk_count % 250 == 0:
            print(
                "Audio de resposta enviado: "
                f"chunks={self._output_chunk_count} bytes={self._output_byte_count}"
            )
        await self._send_to_active_client(pcm_bytes)

    async def end_output_audio(self) -> None:
        self._recorder.end_output_segment()
        self._assistant_output_active = False
        self._assistant_output_started_at = 0.0
        self._assistant_output_last_audio_at = 0.0
        if self._assistant_buffer_bytes:
            self._assistant_buffer_expires_at = (
                time.monotonic() + self.audio_config.assistant_input_buffer_max_ms / 1000
            )
            print(
                "Audio guardado durante fala da IA aguardando proxima fala: "
                f"bytes={self._assistant_buffer_bytes} "
                f"max_wait={self.audio_config.assistant_input_buffer_max_ms}ms"
            )
        print(
            "Audio de resposta finalizado: "
            f"chunks={self._output_chunk_count} bytes={self._output_byte_count}"
        )
        await self._send_json_to_active_client({"type": "assistant_audio_end"})

    def _assistant_output_is_stale(self) -> bool:
        if not self._assistant_output_active:
            return False
        timeout = max(0.5, self.audio_config.assistant_output_stale_timeout_ms / 1000)
        last_audio_at = self._assistant_output_last_audio_at or self._assistant_output_started_at
        return bool(last_audio_at) and time.monotonic() - last_audio_at >= timeout

    async def publish_event(self, event_type: str, payload: dict) -> None:
        if event_type == "status":
            print(f"[status] {payload.get('message', '')}")
        elif event_type == "error":
            print(f"[erro] {payload.get('message', '')}")
        elif event_type == "input_transcript":
            print(f"\n[voce/ws] {payload.get('text', '')}")
        elif event_type == "output_transcript":
            print(f"\n[assistente/ws] {payload.get('text', '')}")
        elif event_type == "unreal_tool_event":
            print(f"[tool->unreal] {payload}")

        await self._send_json({"type": event_type, **payload})
