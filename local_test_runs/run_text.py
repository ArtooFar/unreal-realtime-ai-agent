from __future__ import annotations

import asyncio
import json
import urllib.parse
from typing import Any

from common import ROOT_DIR, source_paths
from websockets.asyncio.client import connect

from realtime_unreal.config import AppConfig
from realtime_unreal.providers.gemini import _gemini_function_declaration
from realtime_unreal.source_search import SourceSearchService
from realtime_unreal.tools import ToolRegistry
from realtime_unreal.transports.base import AudioInputEvent, AudioTransport


class TextConsoleTransport(AudioTransport):
    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def read_input_event(self) -> AudioInputEvent:
        return AudioInputEvent("clear")

    async def begin_output_audio(self) -> None:
        pass

    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        pass

    async def end_output_audio(self) -> None:
        pass

    async def publish_event(self, event_type: str, payload: dict) -> None:
        if event_type == "tool_call":
            print(f"\n[tool] {payload.get('name')} {payload.get('arguments', '')}")
        elif event_type == "status":
            print(f"[status] {payload.get('message', '')}")
        elif event_type == "error":
            print(f"[erro] {payload.get('message', '')}")
        else:
            print(f"[evento:{event_type}] {payload}")


class GeminiLiveTextConsole:
    def __init__(self, config: AppConfig):
        self.config = config
        self.transport = TextConsoleTransport()
        self.source_search = SourceSearchService(config)
        self.tools = ToolRegistry(
            self.transport,
            source_search=self.source_search,
        )
        self.websocket = None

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

    def _enabled_tool_names(self) -> set[str]:
        names: set[str] = set()
        if self.config.gemini.enable_source_search_tool:
            names.add("search_sources")
        if self.config.gemini.enable_unreal_event_tool:
            names.add("send_unreal_event")
        return names

    def _tool_declarations(self) -> list[dict]:
        enabled_names = self._enabled_tool_names()
        return [
            _gemini_function_declaration(declaration)
            for declaration in self.tools.declarations()
            if declaration.get("name") in enabled_names
        ]

    def _instructions(self) -> str:
        parts = [self.config.gemini.system_prompt or ""]
        if self.source_search.is_configured and self.config.gemini.enable_source_search_tool:
            parts.append(
                "Quando precisar responder com base nos arquivos da pasta de fontes, "
                "chame a ferramenta search_sources com uma consulta curta e use apenas "
                "os trechos retornados como apoio interno."
            )
        return "\n\n".join(part.strip() for part in parts if part.strip())

    async def _send_json(self, payload: dict) -> None:
        await self.websocket.send(json.dumps(payload))

    async def _setup_session(self) -> None:
        setup: dict[str, Any] = {
            "model": self._model_name(),
            "generationConfig": {"responseModalities": ["TEXT"]},
        }
        instructions = self._instructions()
        if instructions:
            setup["systemInstruction"] = {"parts": [{"text": instructions}]}
        declarations = self._tool_declarations()
        if declarations:
            setup["tools"] = [{"functionDeclarations": declarations}]
        await self._send_json({"setup": setup})

    async def _send_user_text(self, text: str) -> None:
        await self._send_json(
            {
                "clientContent": {
                    "turns": [
                        {
                            "role": "user",
                            "parts": [{"text": text}],
                        }
                    ],
                    "turnComplete": True,
                }
            }
        )

    async def _handle_tool_call(self, tool_call: dict[str, Any]) -> None:
        name = tool_call.get("name")
        args = tool_call.get("args") or {}
        call_id = tool_call.get("id")
        if not name:
            return

        await self.transport.publish_event(
            "tool_call",
            {"name": name, "call_id": call_id, "arguments": json.dumps(args)},
        )
        result = await self.tools.execute(name, json.dumps(args))
        response: dict[str, Any] = {"name": name, "response": result}
        if call_id:
            response["id"] = call_id
        await self._send_json({"toolResponse": {"functionResponses": [response]}})

    async def _receive_response(self) -> None:
        printed_anything = False
        while True:
            event = json.loads(await self.websocket.recv())
            if "error" in event:
                print(f"\n[erro] {event['error']}")
                return
            if "setupComplete" in event:
                continue
            tool_call = event.get("toolCall")
            if isinstance(tool_call, dict):
                for function_call in tool_call.get("functionCalls", []):
                    if isinstance(function_call, dict):
                        await self._handle_tool_call(function_call)
                continue
            content = event.get("serverContent")
            if not isinstance(content, dict):
                continue
            model_turn = content.get("modelTurn", {})
            parts = model_turn.get("parts", []) if isinstance(model_turn, dict) else []
            for part in parts:
                if isinstance(part, dict) and part.get("text"):
                    print(part["text"], end="", flush=True)
                    printed_anything = True
            if content.get("turnComplete"):
                if printed_anything:
                    print()
                return

    async def run(self) -> None:
        message = await self.source_search.prepare()
        print(f"[status] {message}")

        async with self._connection() as websocket:
            self.websocket = websocket
            await self._setup_session()
            print("[status] Console Gemini conectado. Digite /sair para encerrar.")
            while True:
                user_text = await asyncio.to_thread(input, "\nvoce> ")
                user_text = user_text.strip()
                if not user_text:
                    continue
                if user_text.lower() in {"/sair", "/exit", "/quit"}:
                    return
                await self._send_user_text(user_text)
                print("ia> ", end="", flush=True)
                await self._receive_response()


def _project_path(path: str) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    return ROOT_DIR / value


async def main() -> None:
    config = AppConfig.from_env(ai_provider="gemini", source_files=source_paths())
    app = GeminiLiveTextConsole(config)
    await app.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
