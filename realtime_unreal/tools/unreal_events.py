from __future__ import annotations

from typing import Any

from .registry import ToolContext


async def send_unreal_event(
    ctx: ToolContext,
    event_type: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Envia um evento estruturado para a aplicacao Unreal.

    Use para pedir mudancas visuais, animacoes, estados de NPC ou acoes do
    mundo. A Unreal recebe esse evento como JSON pelo WebSocket.

    Args:
        event_type: Nome curto do evento para a Unreal.
        payload: Dados JSON que a Unreal deve interpretar.
    """

    if not isinstance(payload, dict):
        payload = {"value": payload}

    await ctx.transport.publish_event(
        "unreal_tool_event",
        {"event_type": event_type, "payload": payload},
    )
    return {"ok": True, "event_type": event_type}


async def eject_bb84_placed_object(
    ctx: ToolContext,
    socket_id: str = "",
    only_current_tutorial_error: bool = True,
    eject_distance: float = 35.0,
    impulse_strength: float = 250.0,
) -> dict[str, Any]:
    """Pede para a Unreal ejetar uma peca BB84 encaixada.

    Use quando a fase tutorial BB84 indicar que uma peca errada ficou encaixada
    e o usuario pediu ajuda para retirar, ou quando for necessario liberar um
    socket especifico.

    Args:
        socket_id: SocketId especifico a liberar. Pode ficar vazio quando only_current_tutorial_error for true.
        only_current_tutorial_error: Se true, ejeta apenas a ultima peca errada registrada pelo tutorial.
        eject_distance: Distancia em centimetros para afastar a peca apos liberar o socket.
        impulse_strength: Impulso fisico opcional aplicado se a peca estiver simulando fisica.
    """

    await ctx.transport.publish_event(
        "unreal_tool_event",
        {
            "event_type": "bb84_eject_placed_object",
            "payload": {
                "socket_id": socket_id,
                "only_current_tutorial_error": only_current_tutorial_error,
                "eject_distance": eject_distance,
                "impulse_strength": impulse_strength,
            },
        },
    )
    return {
        "ok": True,
        "event_type": "bb84_eject_placed_object",
        "socket_id": socket_id,
        "only_current_tutorial_error": only_current_tutorial_error,
    }
