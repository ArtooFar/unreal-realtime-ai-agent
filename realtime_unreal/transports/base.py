from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal


AudioInputEventType = Literal["audio", "start", "commit", "clear", "agent_context"]


@dataclass(slots=True)
class AudioInputEvent:
    type: AudioInputEventType
    data: bytes = b""
    payload: dict[str, Any] | None = None


class AudioTransport(ABC):
    @abstractmethod
    async def start(self) -> None:
        pass

    @abstractmethod
    async def stop(self) -> None:
        pass

    @abstractmethod
    async def read_input_event(self) -> AudioInputEvent:
        pass

    @abstractmethod
    async def begin_output_audio(self) -> None:
        pass

    @abstractmethod
    async def write_output_audio(self, pcm_bytes: bytes) -> None:
        pass

    @abstractmethod
    async def end_output_audio(self) -> None:
        pass

    @abstractmethod
    async def publish_event(self, event_type: str, payload: dict) -> None:
        pass
