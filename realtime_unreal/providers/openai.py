from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

from websockets.asyncio.client import connect

from ..config import AppConfig
from ..transports.base import AudioInputEvent, AudioTransport
from .base import RealtimeProviderSession


class OpenAIRealtimeSession(RealtimeProviderSession):
    def __init__(self, config: AppConfig, transport: AudioTransport):
        super().__init__(config, transport)
        self._response_audio_started = False
        self._response_in_progress = False
        self._pending_response_create = False
        self._input_transcript_text = ""
        self._output_transcript_text = ""
        self._output_transcript_had_delta = False
        self._manual_audio_bytes = 0

    def _connection(self):
        url = f"wss://api.openai.com/v1/realtime?model={self.config.openai.model}"
        headers = {"Authorization": f"Bearer {self.config.openai.api_key}"}
        try:
            return connect(url, additional_headers=headers, max_size=None)
        except TypeError:
            return connect(url, extra_headers=headers, max_size=None)

    def _voice_config(self) -> str | dict:
        if self.config.openai.custom_voice_id:
            return {"id": self.config.openai.custom_voice_id}
        return self.config.openai.voice

    def _turn_detection_config(self) -> dict | None:
        mode = self.config.openai.turn_detection
        if mode == "manual":
            return None
        if mode == "semantic_vad":
            return {
                "type": "semantic_vad",
                "eagerness": "medium",
                "create_response": False,
                "interrupt_response": False,
            }
        return {
            "type": "server_vad",
            "threshold": 0.5,
            "prefix_padding_ms": 300,
            "silence_duration_ms": 500,
            "create_response": False,
            "interrupt_response": False,
        }

    def _noise_reduction_config(self) -> dict | None:
        mode = (self.config.openai.input_noise_reduction or "").strip().lower()
        if mode in ("", "none", "off", "false", "0", "null"):
            return None
        if mode not in ("near_field", "far_field"):
            mode = "near_field"
        return {"type": mode}

    def _transcription_config(self) -> dict:
        transcription = {
            "model": self.config.openai.transcription_model,
            "language": self.config.openai.input_language,
        }
        if self.config.openai.transcription_prompt:
            transcription["prompt"] = self.config.openai.transcription_prompt
        return transcription

    def _session_update_event(self) -> dict:
        tools = self._tool_declarations()

        return {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "model": self.config.openai.model,
                "instructions": self._instructions(),
                "output_modalities": ["audio"],
                "audio": {
                    "input": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": self.config.audio.realtime_rate,
                        },
                        "noise_reduction": self._noise_reduction_config(),
                        "turn_detection": self._turn_detection_config(),
                        "transcription": self._transcription_config(),
                    },
                    "output": {
                        "format": {
                            "type": "audio/pcm",
                            "rate": self.config.audio.realtime_rate,
                        },
                        "voice": self._voice_config(),
                    },
                },
                "tools": tools,
                "tool_choice": "auto",
            },
        }

    def _instructions(self) -> str | None:
        parts = [self.config.openai.system_prompt or ""]
        source_tool_instruction = self._source_tool_instruction()
        if source_tool_instruction:
            parts.append(source_tool_instruction)
        text = "\n\n".join(part.strip() for part in parts if part.strip())
        return text or None

    async def _request_response_when_idle(self) -> None:
        if self._response_in_progress:
            self._pending_response_create = True
            return

        self._pending_response_create = False
        self._response_in_progress = True
        await self._send_json({"type": "response.create"})

    async def _handle_input_event(self, event: AudioInputEvent) -> None:
        if event.type == "start":
            self._manual_audio_bytes = 0
            if self.config.openai.turn_detection == "manual":
                if self._response_audio_started:
                    await self._send_json({"type": "response.cancel"})
                await self._send_json({"type": "input_audio_buffer.clear"})
            return

        if event.type == "audio":
            if not event.data:
                return
            self._manual_audio_bytes += len(event.data)
            await self._send_json(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(event.data).decode("ascii"),
                }
            )
            return

        if event.type == "commit":
            if self.config.openai.turn_detection != "manual":
                return
            if self._manual_audio_bytes <= 0:
                return
            await self._send_json({"type": "input_audio_buffer.commit"})
            await self._send_json({"type": "response.create"})
            self._manual_audio_bytes = 0
            return

        if event.type == "clear":
            self.stop_event.set()

    async def _handle_tool_call(self, item: dict[str, Any]) -> None:
        name = item.get("name")
        call_id = item.get("call_id")
        arguments = item.get("arguments", "")
        if not name or not call_id:
            return

        await self.transport.publish_event(
            "tool_call",
            {"name": name, "call_id": call_id, "arguments": arguments},
        )
        result = await self.tools.execute(name, arguments)
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(result),
                },
            }
        )
        await self._request_response_when_idle()

    async def _maybe_handle_tool_call_from_event(self, event: dict[str, Any]) -> None:
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") == "function_call":
            await self._handle_tool_call(item)
            return

        response = event.get("response")
        output = response.get("output", []) if isinstance(response, dict) else []
        for item in output:
            if isinstance(item, dict) and item.get("type") == "function_call":
                await self._handle_tool_call(item)

    async def _handle_server_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type", "")

        if event_type in ("session.created", "session.updated"):
            await self.transport.publish_event("status", {"message": event_type})
            return

        if event_type == "error":
            error = event.get("error", {})
            error_message = error.get("message", json.dumps(error))
            if "active response in progress" in error_message:
                self._pending_response_create = True
            await self.transport.publish_event(
                "error",
                {"message": error_message},
            )
            return

        if event_type == "input_audio_buffer.speech_started":
            self._input_transcript_text = ""
            await self.transport.publish_event("status", {"message": event_type})
            return

        if event_type == "input_audio_buffer.speech_stopped":
            await self.transport.publish_event("status", {"message": event_type})
            return

        if event_type == "input_audio_buffer.committed":
            await self.transport.publish_event("status", {"message": event_type})
            if self.config.openai.turn_detection != "manual":
                await self._request_response_when_idle()
            return

        if event_type == "response.created":
            self._response_in_progress = True
            self._output_transcript_text = ""
            self._output_transcript_had_delta = False
            return

        if event_type.endswith("input_audio_transcription.delta"):
            delta = event.get("delta", "") or event.get("transcript", "")
            if delta:
                self._input_transcript_text += delta
                await self.transport.publish_event(
                    "input_transcript",
                    {"text": self._input_transcript_text, "partial": True},
                )
            return

        if event_type.endswith("input_audio_transcription.completed"):
            transcript = event.get("transcript", "")
            if transcript:
                self._input_transcript_text = transcript
                await self.transport.publish_event(
                    "input_transcript",
                    {"text": transcript, "partial": False},
                )
            return

        if event_type in ("response.output_audio.delta", "response.audio.delta"):
            if not self._response_audio_started:
                await self.transport.begin_output_audio()
                self._response_audio_started = True
            audio = base64.b64decode(event.get("delta", ""))
            if audio:
                await self.transport.write_output_audio(audio)
            return

        if event_type.endswith("output_audio_transcript.delta") or event_type.endswith("audio_transcript.delta"):
            delta = event.get("delta", "")
            if delta:
                self._output_transcript_had_delta = True
                self._output_transcript_text += delta
                await self.transport.publish_event(
                    "output_transcript",
                    {"text": self._output_transcript_text, "partial": True},
                )
            return

        if event_type in ("response.output_audio.done", "response.audio.done", "response.done"):
            if self._response_audio_started:
                await self.transport.end_output_audio()
                self._response_audio_started = False
            await self._maybe_handle_tool_call_from_event(event)
            if event_type == "response.done":
                self._response_in_progress = False
                if self._pending_response_create:
                    await self._request_response_when_idle()
            return

        if event_type.endswith("output_audio_transcript.done"):
            transcript = event.get("transcript", "") or self._output_transcript_text
            if transcript:
                self._output_transcript_text = transcript
                await self.transport.publish_event(
                    "output_transcript",
                    {"text": transcript, "partial": False},
                )
            return

        if event_type in ("response.output_item.done", "conversation.item.done"):
            await self._maybe_handle_tool_call_from_event(event)

    async def _receive_events_forever(self) -> None:
        async for raw_message in self.websocket:
            if self.stop_event.is_set():
                break
            event = json.loads(raw_message)
            await self._handle_server_event(event)

    async def run(self) -> None:
        await self._prepare_sources()
        await self.transport.start()
        await self.transport.publish_event(
            "status",
            {"message": f"Conectando ao OpenAI Realtime com modelo {self.config.openai.model}..."},
        )

        async with self._connection() as websocket:
            self.websocket = websocket
            await self._send_json(self._session_update_event())
            await self.transport.publish_event("status", {"message": "Sessao OpenAI Realtime conectada."})

            self._sender_task = asyncio.create_task(self._send_audio_forever())
            self._receiver_task = asyncio.create_task(self._receive_events_forever())
            await self.stop_event.wait()
