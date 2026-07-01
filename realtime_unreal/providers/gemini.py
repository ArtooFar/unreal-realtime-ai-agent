from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import urllib.parse
from typing import Any

from websockets.asyncio.client import connect

from ..agent_context import AgentContextDecision
from ..config import AppConfig
from ..transports.base import AudioInputEvent, AudioTransport
from .base import RealtimeProviderSession


class GeminiLiveSession(RealtimeProviderSession):
    def __init__(self, config: AppConfig, transport: AudioTransport):
        super().__init__(config, transport)
        self._response_audio_started = False
        self._input_transcript_text = ""
        self._output_transcript_text = ""
        self._last_output_audio_at = 0.0
        self._output_audio_idle_task: asyncio.Task | None = None
        self._user_turn_active = False
        self._unreal_playback_active = False
        self._autonomous_request_in_flight = False
        self._last_realtime_context_sequence = -1

    def _connection(self):
        query = urllib.parse.urlencode({"key": self.config.gemini.api_key})
        url = (
            "wss://generativelanguage.googleapis.com/ws/"
            "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
            f"?{query}"
        )
        return connect(url, max_size=None)

    def _model_name(self) -> str:
        model = self.config.gemini.model.strip()
        if model.startswith("models/"):
            return model
        return f"models/{model}"

    def _instructions(self) -> str | None:
        parts = [self.config.gemini.system_prompt or ""]
        parts.append(self._agent_context_instruction())
        if self.config.gemini.transcription_prompt:
            parts.append(
                "Instrucao para entender/transcrever a fala do usuario: "
                f"{self.config.gemini.transcription_prompt}"
            )
        source_tool_instruction = self._source_tool_instruction()
        if source_tool_instruction:
            parts.append(source_tool_instruction)
        text = "\n\n".join(part.strip() for part in parts if part.strip())
        return text or None

    def _setup_message(self) -> dict:
        generation_config: dict[str, Any] = {"responseModalities": ["AUDIO"]}
        if self.config.gemini.voice:
            generation_config["speechConfig"] = {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": self.config.gemini.voice}
                }
            }

        setup: dict[str, Any] = {
            "model": self._model_name(),
            "generationConfig": generation_config,
            "realtimeInputConfig": {
                "automaticActivityDetection": {
                    "disabled": True,
                },
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
        }

        instructions = self._instructions()
        if instructions:
            setup["systemInstruction"] = {"parts": [{"text": instructions}]}

        declarations = [
            _gemini_function_declaration(declaration)
            for declaration in self._tool_declarations()
        ]
        if declarations:
            setup["tools"] = [{"functionDeclarations": declarations}]

        return {"setup": setup}

    async def _handle_input_event(self, event: AudioInputEvent) -> None:
        if event.type == "start":
            self._user_turn_active = True
            await self._send_json({"realtimeInput": {"activityStart": {}}})
            await self._send_latest_agent_context_as_realtime_text("user_turn_start")
            return

        if event.type == "audio":
            if not event.data:
                return
            await self._send_json(
                {
                    "realtimeInput": {
                        "audio": {
                            "mimeType": f"audio/pcm;rate={self.config.audio.realtime_rate}",
                            "data": base64.b64encode(event.data).decode("ascii"),
                        }
                    }
                }
            )
            return

        if event.type == "commit":
            await self._send_latest_agent_context_as_realtime_text("user_turn_commit")
            self._user_turn_active = False
            await self._send_json({"realtimeInput": {"activityEnd": {}}})
            return

        if event.type == "agent_context":
            await self._handle_agent_context_update(event.payload or {})
            return

        if event.type == "assistant_audio_finished":
            self._unreal_playback_active = False
            return

        if event.type == "clear":
            self.stop_event.set()

    async def _handle_agent_context_update(self, update: dict[str, Any]) -> None:
        decision = self.agent_context.handle_update(
            update,
            is_user_speaking=self._user_turn_active,
            response_in_progress=(
                self._response_audio_started
                or self._unreal_playback_active
                or self._autonomous_request_in_flight
            ),
        )
        if not decision.should_send_to_model:
            return

        if self._user_turn_active:
            print(
                "Contexto Unreal armazenado para o fim do turno Gemini "
                f"(seq={update.get('context_sequence', '')}, "
                f"score={decision.score}, reason={decision.reason})"
            )
            return

        if not decision.should_request_response:
            print(
                "Contexto Unreal armazenado; envio silencioso imediato ao Gemini adiado "
                f"(seq={update.get('context_sequence', '')}, "
                f"score={decision.score}, reason={decision.reason})"
            )
            return

        text = self.agent_context.build_model_message(update, decision)
        self._autonomous_request_in_flight = True
        await self._send_json(
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": text}]}],
                    "turnComplete": decision.should_request_response,
                }
            }
        )
        print(
            "Contexto Unreal enviado ao Gemini "
            f"(seq={update.get('context_sequence', '')}, "
            f"autonomous={decision.should_request_response}, "
            f"score={decision.score}, reason={decision.reason})"
        )

    async def _send_latest_agent_context_as_realtime_text(self, reason: str) -> None:
        if not self.config.agent_context.enabled or not self.config.agent_context.inject_on_user_turn:
            return

        update = self.agent_context.latest_update
        if not update:
            return

        sequence = self.agent_context.latest_sequence
        if sequence <= self._last_realtime_context_sequence:
            return

        decision = AgentContextDecision(True, False, reason)
        text = self.agent_context.build_model_message(update, decision)
        await self._send_json({"realtimeInput": {"text": text}})
        self._last_realtime_context_sequence = sequence
        print(
            "Contexto Unreal injetado no turno Gemini via realtimeInput.text "
            f"(seq={sequence}, reason={reason})"
        )

    async def _handle_tool_call(self, tool_call: dict[str, Any]) -> None:
        name = tool_call.get("name")
        args = tool_call.get("args") or {}
        call_id = tool_call.get("id")
        if not name:
            return

        print(f"Gemini toolCall: name={name} id={call_id} args={args}")
        await self.transport.publish_event(
            "tool_call",
            {"name": name, "call_id": call_id, "arguments": json.dumps(args)},
        )
        result = await self.tools.execute(name, json.dumps(args))
        print(f"Gemini toolResponse: name={name} id={call_id} result={result}")
        response: dict[str, Any] = {"name": name, "response": result}
        if call_id:
            response["id"] = call_id

        await self._send_json({"toolResponse": {"functionResponses": [response]}})

    async def _begin_output_audio_if_needed(self, mime_type: str) -> None:
        if self._response_audio_started:
            return
        await self.transport.begin_output_audio()
        self._response_audio_started = True
        self._unreal_playback_active = True
        await self.transport.publish_event(
            "status",
            {"message": f"Gemini iniciou audio de resposta ({mime_type})."},
        )

    async def _write_output_audio(self, audio: bytes) -> None:
        self._last_output_audio_at = time.monotonic()
        self._arm_output_audio_idle_watchdog()
        await self.transport.write_output_audio(audio)

    async def _end_output_audio(self, reason: str) -> None:
        self._cancel_output_audio_idle_watchdog()
        if not self._response_audio_started:
            return
        await self.transport.end_output_audio()
        self._response_audio_started = False
        await self.transport.publish_event(
            "status",
            {"message": f"Gemini finalizou audio de resposta ({reason})."},
        )

    def _arm_output_audio_idle_watchdog(self) -> None:
        self._cancel_output_audio_idle_watchdog()
        timeout = max(0.5, self.config.gemini.output_audio_idle_timeout_seconds)
        self._output_audio_idle_task = asyncio.create_task(
            self._end_output_audio_after_idle(timeout, self._last_output_audio_at)
        )

    def _cancel_output_audio_idle_watchdog(self) -> None:
        if self._output_audio_idle_task is not None:
            if self._output_audio_idle_task is not asyncio.current_task():
                self._output_audio_idle_task.cancel()
            self._output_audio_idle_task = None

    async def _end_output_audio_after_idle(self, timeout: float, marker: float) -> None:
        try:
            await asyncio.sleep(timeout)
            if self._response_audio_started and self._last_output_audio_at <= marker:
                await self._end_output_audio(f"sem chunks ha {timeout:.1f}s")
        except asyncio.CancelledError:
            pass

    async def _handle_server_content(self, content: dict[str, Any]) -> None:
        interesting_keys = ", ".join(sorted(content))
        if interesting_keys and interesting_keys != "modelTurn":
            await self.transport.publish_event(
                "status",
                {"message": f"Gemini serverContent: {interesting_keys}"},
            )

        input_transcription = content.get("inputTranscription")
        if isinstance(input_transcription, dict):
            text = input_transcription.get("text", "")
            if text:
                self._input_transcript_text = _merge_transcript_text(
                    self._input_transcript_text,
                    text,
                )
                await self.transport.publish_event(
                    "input_transcript",
                    {"text": self._input_transcript_text, "partial": True},
                )

        output_transcription = content.get("outputTranscription")
        if isinstance(output_transcription, dict):
            text = output_transcription.get("text", "")
            if text:
                if _is_control_transcript_text(text):
                    await self.transport.publish_event(
                        "status",
                        {"message": f"Gemini outputTranscription de controle ignorada: {text}"},
                    )
                else:
                    self._output_transcript_text = _merge_transcript_text(
                        self._output_transcript_text,
                        text,
                    )
                    await self.transport.publish_event(
                        "output_transcript",
                        {"text": self._output_transcript_text, "partial": True},
                    )

        model_turn = content.get("modelTurn", {})
        parts = model_turn.get("parts", []) if isinstance(model_turn, dict) else []
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline_data = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline_data, dict):
                data = inline_data.get("data", "")
                mime_type = inline_data.get("mimeType", inline_data.get("mime_type", ""))
                if data and "audio" in mime_type:
                    await self._begin_output_audio_if_needed(mime_type)
                    await self._write_output_audio(base64.b64decode(data))

        if content.get("interrupted") and self._response_audio_started:
            await self._end_output_audio("interrupted")

        if content.get("turnComplete"):
            self._autonomous_request_in_flight = False
            if self._response_audio_started:
                await self._end_output_audio("turnComplete")
            if self._input_transcript_text:
                await self.transport.publish_event(
                    "input_transcript",
                    {"text": self._input_transcript_text, "partial": False},
                )
            if self._output_transcript_text:
                await self.transport.publish_event(
                    "output_transcript",
                    {"text": self._output_transcript_text, "partial": False},
                )
            self._input_transcript_text = ""
            self._output_transcript_text = ""

    async def _handle_server_event(self, event: dict[str, Any]) -> None:
        if "error" in event:
            await self.transport.publish_event("error", {"message": json.dumps(event["error"])})
            return

        if "setupComplete" in event:
            await self.transport.publish_event("status", {"message": "Sessao Gemini Live conectada."})
            return

        if "serverContent" in event:
            await self._handle_server_content(event["serverContent"])
            return

        tool_call = event.get("toolCall")
        if isinstance(tool_call, dict):
            for function_call in tool_call.get("functionCalls", []):
                if isinstance(function_call, dict):
                    await self._handle_tool_call(function_call)
            return

        if "toolCallCancellation" in event:
            await self.transport.publish_event(
                "status",
                {"message": f"Gemini cancelou tool calls: {event['toolCallCancellation']}"},
            )
            return

        if "goAway" in event:
            await self.transport.publish_event(
                "status",
                {"message": f"Gemini vai encerrar a sessao: {event['goAway']}"},
            )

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
            {"message": f"Conectando ao Gemini Live com modelo {self.config.gemini.model}..."},
        )

        async with self._connection() as websocket:
            self.websocket = websocket
            await self._send_json(self._setup_message())

            self._sender_task = asyncio.create_task(self._send_audio_forever())
            self._receiver_task = asyncio.create_task(self._receive_events_forever())
            await self.stop_event.wait()

    async def shutdown(self) -> None:
        self._cancel_output_audio_idle_watchdog()
        await super().shutdown()


def _gemini_function_declaration(tool_declaration: dict) -> dict:
    parameters = json.loads(json.dumps(tool_declaration.get("parameters", {"type": "object"})))
    _strip_gemini_unsupported_schema_fields(parameters)
    return {
        "name": tool_declaration["name"],
        "description": tool_declaration.get("description", ""),
        "parameters": parameters,
    }


def _merge_transcript_text(previous: str, incoming: str) -> str:
    incoming = str(incoming)
    if not previous:
        return incoming
    if not incoming:
        return previous
    if incoming.startswith(previous):
        return incoming
    if previous.startswith(incoming):
        return previous

    max_overlap = min(len(previous), len(incoming))
    for overlap in range(max_overlap, 0, -1):
        if previous[-overlap:] == incoming[:overlap]:
            return previous + incoming[overlap:]
    return previous + incoming


CONTROL_TRANSCRIPT_RE = re.compile(r"^<ctrl\d+>$", re.IGNORECASE)


def _is_control_transcript_text(text: str) -> bool:
    return bool(CONTROL_TRANSCRIPT_RE.fullmatch(str(text).strip()))


def _strip_gemini_unsupported_schema_fields(schema: Any) -> None:
    if isinstance(schema, dict):
        schema.pop("additionalProperties", None)
        for value in schema.values():
            _strip_gemini_unsupported_schema_fields(value)
    elif isinstance(schema, list):
        for item in schema:
            _strip_gemini_unsupported_schema_fields(item)
