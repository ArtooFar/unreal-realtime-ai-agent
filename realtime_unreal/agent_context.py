from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from .config import AgentContextConfig


@dataclass(slots=True)
class AgentContextDecision:
    should_send_to_model: bool
    should_request_response: bool
    reason: str
    score: int = 0


@dataclass(slots=True)
class _ModelProfile:
    autonomous_score_threshold: int
    autonomous_cooldown_seconds: float
    max_context_chars: int


class AgentContextManager:
    """Mantem estado recebido da Unreal e decide como expor isso ao modelo.

    A Unreal deve enviar tudo. Este gerenciador e o filtro: ele sempre pode
    injetar contexto no modelo, mas so pede fala autonoma em eventos fortes.
    """

    def __init__(
        self,
        config: AgentContextConfig,
        *,
        provider_name: str,
        model_name: str,
    ):
        self.config = config
        self.provider_name = provider_name
        self.model_name = model_name
        self.profile = self._build_model_profile(provider_name, model_name)
        self.latest_update: dict[str, Any] | None = None
        self._last_context_sequence = 0
        self._last_autonomous_response_at = 0.0
        self._failure_counts: dict[str, tuple[int, float]] = {}

    @property
    def latest_sequence(self) -> int:
        return self._last_context_sequence

    def handle_update(
        self,
        update: dict[str, Any],
        *,
        is_user_speaking: bool,
        response_in_progress: bool,
    ) -> AgentContextDecision:
        if not self.config.enabled:
            return AgentContextDecision(False, False, "agent context disabled")

        self.latest_update = update
        self._last_context_sequence = self._sequence_from_update(update)

        score = self._autonomous_score(update)
        tutorial_narration = self._is_tutorial_narration_update(update)
        trigger = str(update.get("trigger", ""))
        if trigger == "initial_state":
            if (
                self.config.autonomous_response_enabled
                and not is_user_speaking
                and not response_in_progress
                and self._has_active_tutorial(update)
            ):
                self._last_autonomous_response_at = time.monotonic()
                return AgentContextDecision(
                    True,
                    True,
                    "active tutorial connection resync",
                    max(score, self.profile.autonomous_score_threshold),
                )
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "initial context only",
                score,
            )

        if not self.config.autonomous_response_enabled:
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "autonomous responses disabled",
                score,
            )

        if is_user_speaking:
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "user is speaking",
                score,
            )

        if response_in_progress:
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "assistant response already in progress",
                score,
            )

        if not self.config.send_silent_updates and score < self.profile.autonomous_score_threshold:
            return AgentContextDecision(False, False, "stored for next user turn", score)

        now = time.monotonic()
        cooldown = self.profile.autonomous_cooldown_seconds
        if not tutorial_narration and now - self._last_autonomous_response_at < cooldown:
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "autonomous cooldown",
                score,
            )

        if score < self.profile.autonomous_score_threshold:
            return AgentContextDecision(
                self.config.send_silent_updates,
                False,
                "score below threshold",
                score,
            )

        self._last_autonomous_response_at = now
        return AgentContextDecision(True, True, "critical context event", score)

    def build_model_message(self, update: dict[str, Any], decision: AgentContextDecision) -> str:
        focus_event = update.get("focus_event")
        snapshot = update.get("snapshot") if isinstance(update.get("snapshot"), dict) else {}
        systems = snapshot.get("systems") if isinstance(snapshot.get("systems"), dict) else {}
        bb84 = systems.get("bb84") if isinstance(systems.get("bb84"), dict) else {}
        tutorial = systems.get("tutorial") if isinstance(systems.get("tutorial"), dict) else {}

        lines = [
            "CONTEXTO_DA_UNREAL",
            "Esta mensagem e telemetria do jogo, nao e fala do usuario.",
            f"Provider/modelo: {self.provider_name}/{self.model_name}",
            f"Trigger: {update.get('trigger', 'unknown')}",
            f"Sequencia: {update.get('context_sequence', self._last_context_sequence)}",
        ]

        if isinstance(focus_event, dict):
            lines.extend(
                [
                    "",
                    "Evento atual:",
                    f"- dominio: {focus_event.get('domain', '')}",
                    f"- tipo: {focus_event.get('type', '')}",
                    f"- origem: {focus_event.get('source_id', '')}",
                    f"- critico: {focus_event.get('critical', False)}",
                    f"- mensagem: {focus_event.get('message', '')}",
                ]
            )
            fields = focus_event.get("fields")
            if isinstance(fields, dict) and fields:
                compact_fields = {
                    key: value
                    for key, value in fields.items()
                    if key
                    in {
                        "action",
                        "state_summary",
                        "socket_id",
                        "place_anchor_id",
                        "actor",
                        "placed",
                        "last_feedback",
                        "last_feedback_was_failure",
                        "phase",
                        "step_id",
                        "step_index",
                        "step_count",
                        "current_step_id",
                        "expected_actor_tag",
                        "expected_socket_id",
                        "status",
                        "source_button",
                        "visual_mode",
                        "reached_sensor0",
                        "reached_sensor1",
                    }
                }
                if compact_fields:
                    lines.append(f"- dados: {json.dumps(compact_fields, ensure_ascii=False)}")

        world = snapshot.get("world") if isinstance(snapshot.get("world"), dict) else {}
        player = snapshot.get("player") if isinstance(snapshot.get("player"), dict) else {}
        if world:
            lines.extend(["", f"Mundo: mapa={world.get('map_name', '')} tempo={world.get('time_seconds', '')}"])
        if player:
            lines.append(f"Player: pawn={player.get('pawn', '')} pos={json.dumps(player.get('location', {}), ensure_ascii=False)}")

        if bb84:
            lines.extend(["", "Estado BB84:"])
            controllers = bb84.get("controllers") if isinstance(bb84.get("controllers"), list) else []
            if controllers:
                controller = controllers[0] if isinstance(controllers[0], dict) else {}
                lines.extend(
                    [
                        f"- resumo: {controller.get('state_summary', '')}",
                        f"- alice_bit: {controller.get('alice_bit', '')}",
                        f"- alice_basis: {controller.get('alice_basis', '')}",
                        f"- bob_basis: {controller.get('bob_basis', '')}",
                        f"- photon_pending: {controller.get('photon_pending', '')}",
                        f"- last_measurement: {controller.get('last_measured_bit', '')}",
                        f"- last_measurement_valid: {controller.get('last_measurement_valid', '')}",
                        f"- reached_sensor0: {controller.get('last_propagation_reached_sensor0', '')}",
                        f"- reached_sensor1: {controller.get('last_propagation_reached_sensor1', '')}",
                        f"- visual_mode: {controller.get('photon_visual_mode', '')}",
                        f"- last_feedback: {controller.get('last_feedback', '')}",
                        f"- last_feedback_was_failure: {controller.get('last_feedback_was_failure', '')}",
                    ]
                )

            sockets = bb84.get("placement_sockets") if isinstance(bb84.get("placement_sockets"), list) else []
            placed = [
                {
                    "socket_id": item.get("socket_id"),
                    "actor": item.get("placed_actor"),
                    "tags": item.get("placed_actor_tags"),
                }
                for item in sockets
                if isinstance(item, dict) and item.get("placed")
            ]
            lines.append(f"- pecas_encaixadas: {json.dumps(placed, ensure_ascii=False)}")

        if tutorial:
            lines.extend(
                [
                    "",
                    "Fase tutorial:",
                    f"- ativa: {tutorial.get('active', False)}",
                    f"- concluida: {tutorial.get('completed', False)}",
                    f"- aguardando_pegar_peca: {tutorial.get('waiting_for_piece_pickup', False)}",
                    f"- etapa: {tutorial.get('step_index', '')}/{tutorial.get('step_count', '')}",
                    f"- titulo: {tutorial.get('current_title', '')}",
                    f"- instrucao: {tutorial.get('current_instruction', '')}",
                    f"- esperado: peca={tutorial.get('expected_actor_tag', '')} socket={tutorial.get('expected_socket_id', '')}",
                    f"- status: {tutorial.get('status', '')}",
                    f"- ultimo_status: {tutorial.get('last_message', '')}",
                ]
            )

        recent_events = update.get("recent_events")
        if isinstance(recent_events, list) and recent_events:
            lines.extend(["", "Historico recente de acoes e eventos:"])
            for event in recent_events[-8:]:
                if not isinstance(event, dict):
                    continue
                fields = event.get("fields") if isinstance(event.get("fields"), dict) else {}
                compact_fields = {
                    key: value
                    for key, value in fields.items()
                    if key
                    in {
                        "action",
                        "actor",
                        "socket_id",
                        "step_id",
                        "step_index",
                        "status",
                        "last_feedback",
                        "last_feedback_was_failure",
                        "visual_mode",
                        "reached_sensor0",
                        "reached_sensor1",
                    }
                }
                suffix = (
                    f" dados={json.dumps(compact_fields, ensure_ascii=False)}"
                    if compact_fields
                    else ""
                )
                lines.append(
                    f"- #{event.get('sequence', '')} "
                    f"{event.get('domain', '')}.{event.get('type', '')}: "
                    f"{event.get('message', '')}{suffix}"
                )

        if decision.should_request_response:
            event_type = str(focus_event.get("type", "")) if isinstance(focus_event, dict) else ""
            if update.get("trigger") == "initial_state" and tutorial.get("active", False):
                lines.extend(
                    [
                        "",
                        "Instrucao:",
                        "A conexao com a Unreal aconteceu depois que o tutorial ja estava ativo.",
                        "Retome a orientacao agora para que o jogador nao fique sem a apresentacao da fase atual.",
                        "Se esta for a primeira etapa, apresente-se brevemente, diga que o quadro e o guia principal e apresente a peca atual em ate duas frases.",
                        "Nao diga que a acao atual ja foi concluida; descreva o que o jogador deve fazer agora.",
                    ]
                )
            elif event_type == "tutorial_started":
                lines.extend(
                    [
                        "",
                        "Instrucao:",
                        "Apresente-se brevemente como assistente disponivel para ajudar durante o experimento.",
                        "Explique que o quadro e o guia principal e que o jogador deve seguir as instrucoes dele sem esperar sua fala.",
                        "A fase e a peca acabaram de aparecer: elas ainda nao foram pegas, encaixadas nem concluidas.",
                        "Depois apresente a peca em ate duas frases, acrescentando uma explicacao util alem do texto do quadro.",
                    ]
                )
            elif event_type == "tutorial_step_started":
                lines.extend(
                    [
                        "",
                        "Instrucao:",
                        "Explique esta nova etapa em duas ou tres frases curtas.",
                        "A instrucao acabou de ser apresentada e o jogador ainda nao realizou a acao atual. Fale no futuro ou no imperativo; nao parabenize como se ja tivesse sido feita.",
                        "Use o quadro como guia, mas acrescente uma observacao conceitual util que nao esteja apenas repetindo o texto.",
                        "Nao mande o jogador esperar sua fala; ele pode continuar seguindo o quadro.",
                    ]
                )
            elif event_type == "tutorial_completed":
                lines.extend(
                    [
                        "",
                        "Instrucao:",
                        "Parabenize brevemente pela conclusao.",
                    ]
                )
            else:
                lines.extend(
                    [
                        "",
                        "Instrucao:",
                        "Se isso merece ajuda imediata, responda agora em portugues do Brasil, curto e contextual.",
                        "Nao narre JSON nem diga que recebeu telemetria. Ajude o jogador como se estivesse vendo o experimento.",
                    ]
                )
        else:
            lines.extend(
                [
                    "",
                    "Instrucao:",
                    "Atualize seu contexto interno. Nao responda apenas por esta mensagem.",
                    "Use essas informacoes na proxima fala do usuario ou se uma regra futura pedir resposta autonoma.",
                ]
            )

        text = "\n".join(lines)
        if len(text) <= self.profile.max_context_chars:
            return text
        return text[: self.profile.max_context_chars - 80].rstrip() + "\n[contexto truncado]"

    def _sequence_from_update(self, update: dict[str, Any]) -> int:
        value = update.get("context_sequence", 0)
        try:
            return int(value)
        except (TypeError, ValueError):
            focus_event = update.get("focus_event")
            if isinstance(focus_event, dict):
                try:
                    return int(focus_event.get("sequence", 0))
                except (TypeError, ValueError):
                    return 0
            return 0

    def _autonomous_score(self, update: dict[str, Any]) -> int:
        focus_event = update.get("focus_event")
        if not isinstance(focus_event, dict):
            return 0

        event_type = str(focus_event.get("type", "")).lower()
        message = str(focus_event.get("message", "")).lower()
        critical = bool(focus_event.get("critical", False))

        score = 0
        if critical:
            score += 2
        if event_type in {"failure", "error"}:
            score += 2
        if event_type in {"piece_removed"}:
            score += 1

        if event_type in {"tutorial_started", "tutorial_step_started", "tutorial_completed"}:
            score += 5
        if any(
            marker in message
            for marker in (
                "falha",
                "indisponivel",
                "nada para medir",
                "nao encontrou",
                "encaixe",
                "incompleto",
                "perdido",
            )
        ):
            score += 1

        if event_type == "failure":
            score += self._repeated_failure_bonus(message)

        return score

    @staticmethod
    def _is_tutorial_narration_update(update: dict[str, Any]) -> bool:
        focus_event = update.get("focus_event")
        if not isinstance(focus_event, dict):
            return False
        return str(focus_event.get("type", "")) in {
            "tutorial_started",
            "tutorial_step_started",
            "tutorial_completed",
        }

    @staticmethod
    def _has_active_tutorial(update: dict[str, Any]) -> bool:
        snapshot = update.get("snapshot")
        systems = snapshot.get("systems") if isinstance(snapshot, dict) else None
        tutorial = systems.get("tutorial") if isinstance(systems, dict) else None
        return bool(
            isinstance(tutorial, dict)
            and tutorial.get("active", False)
            and not tutorial.get("completed", False)
        )

    def _repeated_failure_bonus(self, message: str) -> int:
        key = message.strip()[:160] or "<empty>"
        now = time.monotonic()
        count, first_seen = self._failure_counts.get(key, (0, now))
        if now - first_seen > self.config.repeated_failure_window_seconds:
            count = 0
            first_seen = now
        count += 1
        self._failure_counts[key] = (count, first_seen)
        return 1 if count >= self.config.repeated_failure_threshold else 0

    def _build_model_profile(self, provider_name: str, model_name: str) -> _ModelProfile:
        provider = provider_name.lower()
        model = model_name.lower()
        threshold = self.config.autonomous_score_threshold
        cooldown = self.config.autonomous_cooldown_seconds
        max_chars = self.config.max_context_chars

        if provider == "gemini":
            cooldown += 2.0
            if "native-audio" in model or "audio" in model:
                threshold += 1
                cooldown += 2.0
                max_chars = min(max_chars, 2500)
            elif "flash" in model:
                threshold += 1
                max_chars = min(max_chars, 4500)
            elif "pro" in model:
                threshold = max(2, threshold - 1)

        return _ModelProfile(
            autonomous_score_threshold=threshold,
            autonomous_cooldown_seconds=cooldown,
            max_context_chars=max_chars,
        )


def agent_context_system_instruction() -> str:
    return (
        "Voce tambem recebera mensagens CONTEXTO_DA_UNREAL com telemetria do jogo. "
        "Essas mensagens nao sao fala do usuario. Use-as para entender ambiente, progresso, "
        "erros, botoes pressionados e pecas encaixadas. Quando a mensagem pedir apenas para "
        "atualizar contexto interno, nao responda. Quando ela pedir ajuda imediata, responda "
        "curto, em portugues do Brasil, sem mencionar JSON, telemetria ou detalhes internos. "
        "Nunca diga que executou, soltou, ejetou ou moveu uma peca sem chamar a ferramenta "
        "apropriada e receber ok=true. Para liberar uma peca presa no encaixe BB84, use "
        "eject_bb84_placed_object. Se nao chamar a ferramenta, apenas explique ao jogador "
        "como ele mesmo pode retirar a peca."
    )
