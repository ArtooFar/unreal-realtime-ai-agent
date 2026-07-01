from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

from ..source_search import SourceSearchService
from ..transports.base import AudioTransport


ToolHandler = Callable[..., Awaitable[dict[str, Any]]]


@dataclass(slots=True)
class ToolContext:
    transport: AudioTransport
    source_search: SourceSearchService | None = None
    agent_context: Any | None = None


class ToolRegistry:
    def __init__(
        self,
        transport: AudioTransport,
        source_search: SourceSearchService | None = None,
        agent_context: Any | None = None,
    ):
        self.context = ToolContext(
            transport=transport,
            source_search=source_search,
            agent_context=agent_context,
        )
        self._handlers = self._load_handlers()

    def declarations(self) -> list[dict]:
        return [
            _function_declaration(name, handler)
            for name, handler in self._handlers.items()
        ]

    async def execute(self, name: str, arguments_json: str) -> dict[str, Any]:
        handler = self._handlers.get(name)
        if handler is None:
            return {"ok": False, "error": f"Tool desconhecida: {name}"}

        try:
            arguments = json.loads(arguments_json or "{}")
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"Argumentos JSON invalidos: {exc}"}

        try:
            if _expects_context(handler):
                return await handler(self.context, **arguments)
            return await handler(**arguments)
        except TypeError as exc:
            return {"ok": False, "error": f"Argumentos invalidos para {name}: {exc}"}
        except Exception as exc:
            return {"ok": False, "error": f"Falha ao executar {name}: {exc}"}

    def _load_handlers(self) -> dict[str, ToolHandler]:
        handlers: dict[str, ToolHandler] = {}
        package_name = __package__
        package = importlib.import_module(package_name)
        package_path = package.__path__

        for module_info in pkgutil.iter_modules(package_path):
            module_name = module_info.name
            if module_name.startswith("_") or module_name in {"registry"}:
                continue

            module = importlib.import_module(f"{package_name}.{module_name}")
            for name, value in inspect.getmembers(module, inspect.iscoroutinefunction):
                if name.startswith("_"):
                    continue
                handlers[name] = value

        return handlers


def _function_declaration(name: str, handler: ToolHandler) -> dict:
    description, parameter_descriptions = _parse_docstring(handler)
    signature = inspect.signature(handler)
    type_hints = get_type_hints(handler)
    properties: dict[str, dict] = {}
    required: list[str] = []

    for parameter_name, parameter in signature.parameters.items():
        if _is_context_parameter(parameter_name):
            continue

        annotation = type_hints.get(parameter_name, Any)
        schema = _schema_for_type(annotation)
        if parameter_name in parameter_descriptions:
            schema["description"] = parameter_descriptions[parameter_name]
        properties[parameter_name] = schema

        if parameter.default is inspect.Parameter.empty:
            required.append(parameter_name)

    return {
        "type": "function",
        "name": name,
        "description": description or name.replace("_", " "),
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


def _expects_context(handler: ToolHandler) -> bool:
    parameters = list(inspect.signature(handler).parameters)
    return bool(parameters and _is_context_parameter(parameters[0]))


def _is_context_parameter(parameter_name: str) -> bool:
    return parameter_name in {"ctx", "context"}


def _schema_for_type(annotation: Any) -> dict:
    if annotation is Any or annotation is inspect.Parameter.empty:
        return {"type": "object", "additionalProperties": True}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is dict or origin is dict:
        return {"type": "object", "additionalProperties": True}
    if annotation is list or origin is list:
        item_type = args[0] if args else Any
        return {"type": "array", "items": _schema_for_type(item_type)}

    if origin in (Union, UnionType):
        non_null_args = [arg for arg in args if arg is not type(None)]
        if len(non_null_args) != len(args):
            schema = _schema_for_type(non_null_args[0] if non_null_args else Any)
            schema["nullable"] = True
            return schema

    return {"type": "object", "additionalProperties": True}


def _parse_docstring(handler: ToolHandler) -> tuple[str, dict[str, str]]:
    docstring = inspect.getdoc(handler) or ""
    if not docstring:
        return "", {}

    lines = docstring.splitlines()
    description_lines: list[str] = []
    parameter_descriptions: dict[str, str] = {}
    in_args = False
    current_param: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            in_args = True
            current_param = None
            continue

        if not in_args:
            description_lines.append(stripped)
            continue

        if not stripped:
            continue

        if ":" in stripped:
            raw_name, raw_description = stripped.split(":", 1)
            name = raw_name.split("(", 1)[0].strip()
            if name:
                current_param = name
                parameter_descriptions[name] = raw_description.strip()
                continue

        if current_param:
            parameter_descriptions[current_param] += f" {stripped}"

    description = " ".join(line for line in description_lines if line)
    return description, parameter_descriptions
