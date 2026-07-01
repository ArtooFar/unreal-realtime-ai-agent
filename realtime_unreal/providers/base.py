from __future__ import annotations

import asyncio
import contextlib
import json
from abc import ABC, abstractmethod

from ..config import AppConfig
from ..agent_context import AgentContextManager, agent_context_system_instruction
from ..source_search import SourceSearchService
from ..tools import ToolRegistry
from ..transports.base import AudioInputEvent, AudioTransport


class RealtimeProviderSession(ABC):
    def __init__(self, config: AppConfig, transport: AudioTransport):
        self.config = config
        self.transport = transport
        self.source_search = SourceSearchService(config)
        self.agent_context = AgentContextManager(
            config.agent_context,
            provider_name=config.ai_provider,
            model_name=self._active_model_name(config),
        )
        self.tools = ToolRegistry(
            transport,
            source_search=self.source_search,
            agent_context=self.agent_context,
        )
        self.stop_event = asyncio.Event()
        self.websocket = None
        self._sender_task: asyncio.Task | None = None
        self._receiver_task: asyncio.Task | None = None
        self._shutdown_started = False

    async def _send_json(self, payload: dict) -> None:
        await self.websocket.send(json.dumps(payload))

    async def _send_audio_forever(self) -> None:
        while not self.stop_event.is_set():
            event = await self.transport.read_input_event()
            await self._handle_input_event(event)

    async def _prepare_sources(self) -> None:
        message = await self.source_search.prepare()
        await self.transport.publish_event("status", {"message": message})

    def _source_tool_instruction(self) -> str | None:
        if not self.source_search.is_configured or not self._source_search_tool_enabled():
            return None
        return (
            "Quando precisar responder com base nos arquivos da pasta de fontes, "
            "chame a ferramenta search_sources com uma consulta curta e use apenas "
            "os trechos retornados como apoio interno. Nao mencione nomes de fontes, "
            "titulos, marcas, fabricantes, produtos ou frases de citacao na resposta falada."
        )

    def _agent_context_instruction(self) -> str:
        return agent_context_system_instruction()

    @staticmethod
    def _active_model_name(config: AppConfig) -> str:
        return config.gemini.model

    def _tool_declarations(self) -> list[dict]:
        declarations = []
        enabled_names = self._enabled_tool_names()
        for declaration in self.tools.declarations():
            if declaration.get("name") in enabled_names:
                declarations.append(declaration)
        return declarations

    def _enabled_tool_names(self) -> set[str]:
        names: set[str] = set()
        if self.config.gemini.enable_source_search_tool:
            names.add("search_sources")
        if self.config.gemini.enable_unreal_event_tool:
            names.add("send_unreal_event")
        if self.config.gemini.enable_bb84_eject_tool:
            names.add("eject_bb84_placed_object")
        return names

    def _source_search_tool_enabled(self) -> bool:
        return bool(self.config.gemini.enable_source_search_tool)

    @abstractmethod
    async def _handle_input_event(self, event: AudioInputEvent) -> None:
        pass

    @abstractmethod
    async def run(self) -> None:
        pass

    async def shutdown(self) -> None:
        if self._shutdown_started:
            return
        self._shutdown_started = True
        self.stop_event.set()

        for task in (self._sender_task, self._receiver_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

        if self.websocket is not None:
            with contextlib.suppress(Exception):
                await self.websocket.close()

        await self.transport.stop()
